# SPDX-FileCopyrightText: 2025-present MatthewDowicz <mjdowicz@gmail.com>
#
# SPDX-License-Identifier: MIT

"""
Tests for training on a fixed partition read from a split manifest.

They cover the weighted InfoVAE loss used for padded batches, the handling of
incomplete batches, and the four training entry points: which observations
reach the data loaders, that the reserved test exposures never do, that the
statistics are fitted on the training exposures only, and what a checkpoint
records. Everything runs on the CPU with a small synthetic dataset.
"""

import importlib.util
import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pandas as pd
import pytest
import torch

from desisky.data import get_validation_mask, sha256sum
from desisky.io import load_or_builtin
from desisky.models.broadband import make_broadbandMLP
from desisky.models.ldm import make_UNet1D_cond
from desisky.models.vae import make_SkyVAE
from desisky.scripts import train_broadband, train_ldm, train_vae
from desisky.training import (
    BroadbandTrainer,
    LatentDiffusionTrainer,
    LDMTrainingConfig,
    NumpyLoader,
    TrainingConfig,
    edm_loss,
    mmd_rbf_biased,
    vae_loss_infovae,
)
from desisky.training.losses import loss_func

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "nersc_train_vae", REPO_ROOT / "scripts" / "nersc_train_vae.py")
nersc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nersc)

LOSS = dict(beta=1e-3, lam=4.0, kernel_sigma=0.5)
MODEL_OF = {"dark": "dark_ldm", "moon": "moon_ldm", "twilight": "twilight_ldm"}


class Captured(Exception):
    """Raised by a stub trainer once it has recorded what it was given."""


def capture_trainer(monkeypatch, module, name):
    """Replace a trainer class by one that records its loaders and config."""
    box = {}

    class Stub:
        def __init__(self, model, config, **kwargs):
            box["model"], box["config"] = model, config

        def train(self, train_loader, validation_loader=None):
            box["train"], box["validation"] = train_loader, validation_loader
            raise Captured

    monkeypatch.setattr(module, name, Stub)
    return box


def run_main(module, monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["prog", *map(str, argv)])
    module.main()


def rows_of(flux):
    """Row number of each spectrum of the fixture dataset."""
    return np.rint(np.asarray(flux)[:, 0] * 128).astype(int)


def expected_rows(dataset, flag, split):
    table = dataset.manifest_table
    return table.loc[table[flag] & (table["split"] == split), "flux_row"].to_numpy()


def leaves(tree):
    return jax.tree_util.tree_leaves(eqx.filter(tree, eqx.is_array))


def vae_arguments(dataset, save_dir, *extra):
    return ["--data-path", dataset.flux_npz, "--metadata-path", dataset.metadata,
            "--split-manifest", dataset.manifest, "--epochs", 1, "--batch-size", 16,
            "--save-dir", save_dir, "--run-name", "infovae_test", *extra]


def ldm_arguments(dataset, variant, vae_path, save_dir, *extra):
    return ["--variant", variant, "--vae-path", vae_path,
            "--data-path", dataset.metadata, "--flux-path", dataset.flux_npy,
            "--split-manifest", dataset.manifest, "--epochs", 1, "--batch-size", 8,
            "--hidden", 8, "--levels", 2, "--emb-dim", 8,
            "--save-dir", save_dir, "--run-name", f"ldm_{variant}_test", *extra]


@pytest.fixture
def vae_checkpoint(partitioned_dataset, monkeypatch):
    """A one-epoch InfoVAE trained on the fixture partition. Not a real model."""
    save_dir = partitioned_dataset.directory / "models"
    run_main(train_vae, monkeypatch, *vae_arguments(partitioned_dataset, save_dir))
    return save_dir / "infovae_test.eqx"


# ---------------------------------------------------------------------------
# Weighted InfoVAE loss
# ---------------------------------------------------------------------------

class TestWeightedLoss:
    @pytest.fixture(scope="class")
    def model(self):
        return make_SkyVAE(in_channels=100, latent_dim=4, key=jr.PRNGKey(0))

    @pytest.fixture(scope="class")
    def batch(self):
        return jr.normal(jr.PRNGKey(1), (16, 100)) * 0.3 + 1.0

    def test_equal_weights_give_the_unweighted_loss(self, model, batch):
        key = jr.PRNGKey(2)
        plain, plain_aux = vae_loss_infovae(model, batch, key, **LOSS)
        weighted, aux = vae_loss_infovae(model, batch, key, weights=jnp.ones(16), **LOSS)
        assert float(weighted) == pytest.approx(float(plain), rel=1e-5)
        for name in ("recon", "kl_weighted", "mmd_weighted"):
            assert float(aux[name]) == pytest.approx(float(plain_aux[name]), rel=1e-4, abs=1e-7)

    def test_padding_rows_do_not_change_the_loss_or_the_gradient(self, model, batch):
        key = jr.PRNGKey(3)
        weights = jnp.concatenate([jnp.ones(10), jnp.zeros(6)])
        with_zeros = batch.at[10:].set(0.0)
        with_other = batch.at[10:].set(50.0)

        def loss(m, x):
            return vae_loss_infovae(m, x, key, weights=weights, **LOSS)[0]

        assert float(loss(model, with_zeros)) == float(loss(model, with_other))
        for a, b in zip(leaves(eqx.filter_grad(loss)(model, with_zeros)),
                        leaves(eqx.filter_grad(loss)(model, with_other))):
            assert np.array_equal(a, b) and np.isfinite(a).all()

    def test_weighted_loss_is_the_loss_of_the_real_rows(self, model, batch):
        key = jr.PRNGKey(4)
        n = 10
        weights = jnp.concatenate([jnp.ones(n), jnp.zeros(6)])
        total, aux = vae_loss_infovae(model, batch, key, weights=weights, **LOSS)

        key_model, key_prior = jax.random.split(key)
        out = model(batch, key_model)
        logvar = jnp.clip(out["logvar"], -10.0, 10.0)
        recon = jnp.mean(optax.l2_loss(out["output"][:n], batch[:n]))
        kl = -0.5 * jnp.mean(
            1 + logvar[:n] - jnp.square(out["mean"][:n]) - jnp.exp(logvar[:n]))
        prior = jax.random.normal(key_prior, shape=out["latent"].shape)
        mmd = mmd_rbf_biased(
            jnp.clip(out["latent"], -10.0, 10.0)[:n], prior[:n], sigma=LOSS["kernel_sigma"])
        expected = recon + LOSS["beta"] * kl + (LOSS["lam"] - LOSS["beta"]) * mmd
        assert float(aux["recon"]) == pytest.approx(float(recon), rel=1e-5)
        assert float(aux["mmd_weighted"]) == pytest.approx(
            float((LOSS["lam"] - LOSS["beta"]) * mmd), rel=1e-4, abs=1e-7)
        assert float(total) == pytest.approx(float(expected), rel=1e-5)

    def test_weighted_mmd_ignores_rows_of_weight_zero(self):
        x = jr.normal(jr.PRNGKey(5), (12, 4))
        y = jr.normal(jr.PRNGKey(6), (12, 4)) + 0.5
        w = jnp.concatenate([jnp.full(8, 1 / 8), jnp.zeros(4)])
        weighted = mmd_rbf_biased(x, y, sigma=0.7, x_weights=w, y_weights=w)
        assert float(weighted) == pytest.approx(
            float(mmd_rbf_biased(x[:8], y[:8], sigma=0.7)), rel=1e-5)
        assert float(mmd_rbf_biased(x, y, sigma=0.7)) == pytest.approx(
            float(mmd_rbf_biased(x, y, sigma=0.7, x_weights=jnp.full(12, 1 / 12))), rel=1e-5)


# ---------------------------------------------------------------------------
# Fixed-size batches of the NERSC script
# ---------------------------------------------------------------------------

class TestPaddedBatches:
    @pytest.fixture
    def configured(self, monkeypatch):
        monkeypatch.setattr(nersc, "_opt", optax.adam(1e-3))
        monkeypatch.setattr(nersc, "_ks", 0.5)
        monkeypatch.setattr(nersc, "_beta", 1e-3)
        monkeypatch.setattr(nersc, "_lam", 4.0)
        monkeypatch.setattr(nersc, "_bs", 8)
        return make_SkyVAE(in_channels=100, latent_dim=4, key=jr.PRNGKey(0))

    def test_padding_keeps_every_observation(self):
        padded, weights, counts = nersc.pad_to_batches(27, 5, 8)
        assert padded.shape == (32, 5) and not padded.any()
        assert weights.tolist() == [1.0] * 27 + [0.0] * 5
        assert counts.tolist() == [8, 8, 8, 3] and counts.sum() == 27
        assert nersc.pad_to_batches(16, 5, 8)[2].tolist() == [8, 8]

    def test_validation_metrics_are_means_over_the_observations(self, configured):
        model = configured
        data = np.asarray(jr.normal(jr.PRNGKey(1), (20, 100)) * 0.3 + 1.0, dtype=np.float32)
        padded, weights, counts = nersc.pad_to_batches(20, 100, 8)
        padded[:20] = data
        key = jr.PRNGKey(9)
        metrics = nersc.evaluate(
            model, jnp.asarray(padded), jnp.asarray(weights), counts, 8, 100, key)

        # the same batches without padding: 8, 8 and 4 observations
        total, n = 0.0, 0
        for start in (0, 8, 16):
            key, subkey = jr.split(key)
            rows = padded[start:start + 8]
            w = jnp.asarray(weights[start:start + 8])
            loss, _ = vae_loss_infovae(model, jnp.asarray(rows), subkey, weights=w,
                                       beta=1e-3, lam=4.0, kernel_sigma=0.5)
            total += float(loss) * int(w.sum())
            n += int(w.sum())
        assert n == 20
        assert metrics["loss"] == pytest.approx(total / n, rel=1e-6)

        garbage = padded.copy()
        garbage[20:] = 99.0
        again = nersc.evaluate(
            model, jnp.asarray(garbage), jnp.asarray(weights), counts, 8, 100, jr.PRNGKey(9))
        assert again == metrics

    def test_training_step_on_a_padded_batch(self, configured):
        model = configured
        opt_state = nersc._opt.init(eqx.filter(model, eqx.is_array))
        padded, weights, counts = nersc.pad_to_batches(11, 100, 8)
        padded[:11] = np.asarray(jr.normal(jr.PRNGKey(1), (11, 100)) * 0.3 + 1.0)
        garbage = padded.copy()
        garbage[11:] = 99.0
        results = []
        for data in (padded, garbage):
            new_model, _, loss, _ = nersc.make_step(
                model, opt_state, jnp.asarray(data), jnp.asarray(weights),
                jnp.array(1), jr.PRNGKey(2))
            results.append((new_model, float(loss)))
        assert np.isfinite(results[0][1]) and results[0][1] == results[1][1]
        changed = False
        for before, a, b in zip(leaves(model), leaves(results[0][0]), leaves(results[1][0])):
            assert np.array_equal(a, b) and np.isfinite(a).all()
            changed |= not np.array_equal(before, a)
        assert changed


# ---------------------------------------------------------------------------
# Incomplete batches in the trainers
# ---------------------------------------------------------------------------

class TestIncompleteBatches:
    def test_broadband_validation_loss_is_a_mean_over_observations(self):
        rng = np.random.default_rng(0)
        inputs = torch.from_numpy(rng.normal(size=(10, 6)).astype(np.float32))
        targets = torch.from_numpy(rng.normal(20.0, 1.0, size=(10, 4)).astype(np.float32))
        dataset = torch.utils.data.TensorDataset(inputs, targets, torch.zeros(10, 1))
        model = make_broadbandMLP(in_size=6, out_size=4, width_size=8, depth=2,
                                  key=jr.PRNGKey(0))
        trainer = BroadbandTrainer(model, TrainingConfig(epochs=1, learning_rate=1e-3,
                                                         save_best=False))
        loss = trainer._evaluate(NumpyLoader(dataset, batch_size=4))   # 4 + 4 + 2
        whole = loss_func(model, jnp.asarray(inputs.numpy()), jnp.asarray(targets.numpy()),
                          loss_name="l2", huber_delta=1.0)
        assert loss == pytest.approx(float(whole), rel=1e-5)

    def test_ldm_trains_with_a_validation_set_smaller_than_the_batch(self):
        # The Twilight sizes: 753 training and 91 validation observations,
        # batch size 256.
        rng = np.random.default_rng(1)

        def loader(n, shuffle):
            latents = torch.from_numpy(rng.normal(size=(n, 1, 8)).astype(np.float32))
            conditioning = torch.from_numpy(rng.normal(size=(n, 4)).astype(np.float32))
            dataset = torch.utils.data.TensorDataset(latents, conditioning)
            return NumpyLoader(dataset, batch_size=256, shuffle=shuffle), dataset

        train_loader, _ = loader(753, True)
        validation_loader, validation = loader(91, False)
        assert [len(batch[0]) for batch in train_loader] == [256, 256, 241]
        assert [len(batch[0]) for batch in validation_loader] == [91]

        model = make_UNet1D_cond(in_ch=1, out_ch=1, meta_dim=4, hidden=8, levels=2,
                                 emb_dim=8, key=jr.PRNGKey(0))
        config = LDMTrainingConfig(epochs=1, learning_rate=1e-4, meta_dim=4,
                                   sigma_data=1.0, save_best=False)
        trainer = LatentDiffusionTrainer(model, config)
        _, _, history = trainer.train(train_loader, validation_loader)
        assert np.isfinite(history.train_losses[0]) and np.isfinite(history.val_losses[0])

        key = jr.PRNGKey(5)
        direct = edm_loss(trainer.model, *(t.numpy() for t in validation.tensors), 1.0,
                          jr.split(key)[1], cfg_dropout_p=0.0,
                          p_mean=config.p_mean, p_std=config.p_std)
        assert trainer._evaluate(trainer.model, validation_loader, key) == pytest.approx(
            float(direct), rel=1e-6)


# ---------------------------------------------------------------------------
# InfoVAE entry points
# ---------------------------------------------------------------------------

class TestVAEEntryPoint:
    def test_loaders_hold_the_manifest_rows(self, partitioned_dataset, monkeypatch, tmp_path):
        box = capture_trainer(monkeypatch, train_vae, "VAETrainer")
        with pytest.raises(Captured):
            run_main(train_vae, monkeypatch, *vae_arguments(partitioned_dataset, tmp_path / "m"))
        train = rows_of(box["train"].dataset)
        validation = rows_of(box["validation"].dataset)
        assert train.tolist() == expected_rows(partitioned_dataset, "eligible_infovae", "train").tolist()
        assert validation.tolist() == expected_rows(
            partitioned_dataset, "eligible_infovae", "validation").tolist()
        test = set(expected_rows(partitioned_dataset, "eligible_infovae", "test"))
        assert len(test) == 15 and not (set(train) | set(validation)) & test
        assert np.array_equal(np.asarray(box["train"].dataset), partitioned_dataset.flux[train])

        config = box["config"]
        expid = partitioned_dataset.table["EXPID"].to_numpy()
        assert config.val_expids == expid[validation].tolist()
        assert config.val_split is None
        assert config.provenance["train_expids"] == expid[train].tolist()
        assert config.provenance["counts"] == {"train": 60, "validation": 15, "reserved_test": 15}
        assert config.provenance["split_manifest"]["sha256"] == sha256sum(
            partitioned_dataset.manifest)
        assert config.provenance["batch_size"] == 16 and config.provenance["seed"] == 42

    def test_checkpoint_records_the_run_and_loads(self, partitioned_dataset, vae_checkpoint):
        model, meta = load_or_builtin("vae", path=vae_checkpoint)
        assert meta["arch"] == {"in_channels": 120, "latent_dim": 8}
        record = meta["provenance"]
        assert record["model"] == "infovae"
        assert record["split_manifest"]["sha256"] == sha256sum(partitioned_dataset.manifest)
        assert record["dataset"]["files"]["flux_clean.npz"]["sha256"] == sha256sum(
            partitioned_dataset.flux_npz)
        assert len(record["train_expids"]) == 60 and len(record["validation_expids"]) == 15
        assert meta["training"]["best_validation_epoch"] == meta["training"]["epoch"] == 0
        assert meta["training"]["config"]["random_seed"] == 42
        # the validation set can be rebuilt from the checkpoint as before
        mask = get_validation_mask(partitioned_dataset.table, meta)
        assert partitioned_dataset.table.loc[mask, "EXPID"].tolist() == record["validation_expids"]
        out = model(jnp.asarray(partitioned_dataset.flux[:3]), jr.PRNGKey(0))
        assert out["output"].shape == (3, 120)

    def test_misaligned_or_incomplete_inputs_stop_the_run(
            self, partitioned_dataset, monkeypatch, tmp_path):
        capture_trainer(monkeypatch, train_vae, "VAETrainer")
        with pytest.raises(SystemExit, match="requires --data-path and --metadata-path"):
            run_main(train_vae, monkeypatch, "--data-path", partitioned_dataset.flux_npz,
                     "--split-manifest", partitioned_dataset.manifest, "--epochs", 1)
        shuffled = partitioned_dataset.table.sample(frac=1.0, random_state=1)
        shuffled.to_csv(partitioned_dataset.metadata, index=False)
        with pytest.raises(SystemExit, match="differs from the manifest"):
            run_main(train_vae, monkeypatch, *vae_arguments(partitioned_dataset, tmp_path / "m"))

    def test_nersc_script_keeps_every_observation(
            self, partitioned_dataset, monkeypatch, tmp_path, capsys):
        run_main(nersc, monkeypatch, "--data-path", partitioned_dataset.flux_npz,
                 "--metadata-path", partitioned_dataset.metadata,
                 "--split-manifest", partitioned_dataset.manifest,
                 "--epochs", 2, "--batch-size", 16, "--print-every", 1,
                 "--save-dir", tmp_path / "m", "--run-name", "nersc_test")
        printed = capsys.readouterr().out
        # 60 = 3 x 16 + 12 and 15 < 16: nothing is trimmed
        assert "Train: 60 (4 batches, last has 12)" in printed
        assert "Validation: 15 (1 batches, last has 15)" in printed
        assert "Reserved test (not loaded): 15" in printed

        model, meta = load_or_builtin("vae", path=tmp_path / "m" / "nersc_test.eqx")
        record = meta["provenance"]
        expid = partitioned_dataset.table["EXPID"].to_numpy()
        assert record["train_expids"] == expid[
            expected_rows(partitioned_dataset, "eligible_infovae", "train")].tolist()
        assert record["validation_expids"] == meta["training"]["val_expids"] == expid[
            expected_rows(partitioned_dataset, "eligible_infovae", "validation")].tolist()
        assert meta["training"]["batch_size"] == 16
        assert np.isfinite(meta["training"]["test_loss"])
        assert all(np.isfinite(leaf).all() for leaf in leaves(model))


# ---------------------------------------------------------------------------
# LDM entry point
# ---------------------------------------------------------------------------

class TestLDMEntryPoint:
    @pytest.mark.parametrize("variant", ["dark", "moon", "twilight"])
    def test_loaders_hold_the_manifest_rows_and_stored_conditioning(
            self, partitioned_dataset, vae_checkpoint, monkeypatch, tmp_path, variant):
        box = capture_trainer(monkeypatch, train_ldm, "LatentDiffusionTrainer")
        with pytest.raises(Captured):
            run_main(train_ldm, monkeypatch, *ldm_arguments(
                partitioned_dataset, variant, vae_checkpoint, tmp_path / "m"))
        flag = f"eligible_{variant}_ldm"
        columns = train_ldm.CONDITIONING_COLS[variant]
        table = partitioned_dataset.table
        train = expected_rows(partitioned_dataset, flag, "train")
        validation = expected_rows(partitioned_dataset, flag, "validation")
        config = box["config"]
        scaler = config.conditioning_scaler

        # statistics from the training rows only
        stored_train = table.iloc[train][columns].to_numpy(np.float32)
        assert scaler["columns"] == columns
        # float32 sums differ in the last digits with the order of summation
        assert np.allclose(scaler["mean"], stored_train.mean(axis=0), rtol=1e-5)
        assert np.allclose(scaler["scale"], stored_train.std(axis=0), rtol=1e-5)

        # the loaders hold exactly those rows, with the conditioning as stored
        for loader, rows in ((box["train"], train), (box["validation"], validation)):
            latents, conditioning = (t.numpy() for t in loader.dataset.tensors)
            assert latents.shape == (len(rows), 1, 8)
            stored = table.iloc[rows][columns].to_numpy(np.float32)
            restored = conditioning * np.array(scaler["scale"]) + np.array(scaler["mean"])
            assert np.allclose(restored, stored, rtol=1e-4)
        train_latents = box["train"].dataset.tensors[0].numpy()
        assert config.sigma_data == pytest.approx(float(np.std(train_latents)), rel=1e-6)

        expid = table["EXPID"].to_numpy()
        assert config.val_expids == expid[validation].tolist()
        record = config.provenance
        assert record["model"] == MODEL_OF[variant]
        assert record["train_expids"] == expid[train].tolist()
        assert record["counts"] == {"train": 20, "validation": 5, "reserved_test": 5}
        assert record["vae_checkpoint"]["sha256"] == sha256sum(vae_checkpoint)
        assert record["preprocessing"]["fitted_on"] == "train"
        assert record["preprocessing"]["sigma_data"] == config.sigma_data

    def test_validation_values_cannot_change_the_training_statistics(
            self, partitioned_dataset, vae_checkpoint, monkeypatch, tmp_path):
        def fitted():
            box = capture_trainer(monkeypatch, train_ldm, "LatentDiffusionTrainer")
            with pytest.raises(Captured):
                run_main(train_ldm, monkeypatch, *ldm_arguments(
                    partitioned_dataset, "dark", vae_checkpoint, tmp_path / "m"))
            config = box["config"]
            return (config.sigma_data, config.conditioning_scaler["mean"],
                    config.conditioning_scaler["scale"])

        def perturb(split):
            rows = expected_rows(partitioned_dataset, "eligible_dark_ldm", split)
            flux = np.load(partitioned_dataset.flux_npy)
            flux[rows, 1:] *= 3.0
            np.save(partitioned_dataset.flux_npy, flux)
            table = pd.read_csv(partitioned_dataset.metadata)
            columns = train_ldm.CONDITIONING_COLS["dark"]
            table.loc[rows, columns] = table.loc[rows, columns] * 2.0 + 7.0
            table.to_csv(partitioned_dataset.metadata, index=False)

        baseline = fitted()
        perturb("validation")
        assert fitted() == baseline
        perturb("test")
        assert fitted() == baseline
        perturb("train")
        changed = fitted()
        assert changed[0] != baseline[0] and changed[1] != baseline[1]

    def test_checkpoint_records_the_run_and_loads(
            self, partitioned_dataset, vae_checkpoint, monkeypatch, tmp_path):
        run_main(train_ldm, monkeypatch, *ldm_arguments(
            partitioned_dataset, "twilight", vae_checkpoint, tmp_path / "m"))
        for name in ("ldm_twilight_test.eqx", "ldm_twilight_test_ema.eqx"):
            model, meta = load_or_builtin("ldm_twilight", path=tmp_path / "m" / name)
            assert meta["arch"]["meta_dim"] == 4
            assert meta["training"]["sigma_data"] > 0
            assert meta["training"]["conditioning_scaler"]["columns"] == (
                train_ldm.CONDITIONING_COLS["twilight"])
            assert meta["training"]["best_validation_epoch"] == 0
            assert meta["training"]["config"]["random_seed"] == 42
            record = meta["provenance"]
            assert record["vae_checkpoint"]["path"] == str(vae_checkpoint.resolve())
            assert record["vae_checkpoint"]["sha256"] == sha256sum(vae_checkpoint)
            assert record["split_manifest"]["sha256"] == sha256sum(partitioned_dataset.manifest)
            assert record["validation_expids"] == meta["training"]["val_expids"]
            assert len(record["train_expids"]) == 20

    def test_the_vae_must_share_the_partition(
            self, partitioned_dataset, vae_checkpoint, monkeypatch, tmp_path):
        capture_trainer(monkeypatch, train_ldm, "LatentDiffusionTrainer")
        arguments = ldm_arguments(partitioned_dataset, "dark", vae_checkpoint, tmp_path / "m")

        without_vae = [a for a in arguments if a not in ("--vae-path", vae_checkpoint)]
        with pytest.raises(SystemExit, match="requires --vae-path"):
            run_main(train_ldm, monkeypatch, *without_vae)

        # a manifest with the same exposures but another partition
        other = partitioned_dataset.manifest_table.assign(
            split=lambda t: t["split"].replace({"validation": "test", "test": "validation"}))
        other_path = partitioned_dataset.directory / "other_manifest.csv"
        other.to_csv(other_path, index=False)
        swapped = [other_path if a == partitioned_dataset.manifest else a for a in arguments]
        with pytest.raises(SystemExit, match="different split manifest"):
            run_main(train_ldm, monkeypatch, *swapped)

        # an InfoVAE trained without a manifest records no partition
        plain_dir = tmp_path / "plain"
        run_main(train_vae, monkeypatch, "--data-path", partitioned_dataset.flux_npz,
                 "--epochs", 1, "--batch-size", 16, "--save-dir", plain_dir,
                 "--run-name", "plain")
        unrecorded = [plain_dir / "plain.eqx" if a == vae_checkpoint else a for a in arguments]
        with pytest.raises(SystemExit, match="does not record a split manifest"):
            run_main(train_ldm, monkeypatch, *unrecorded)


# ---------------------------------------------------------------------------
# Run configuration sent to W&B
# ---------------------------------------------------------------------------

def test_wandb_config_has_the_provenance_without_the_expid_lists():
    from unittest.mock import patch

    from desisky.training import WandbConfig, init_wandb_run

    provenance = {"split_manifest": {"sha256": "abc"}, "counts": {"train": 2},
                  "train_expids": [1, 2], "validation_expids": [3]}
    config = LDMTrainingConfig(epochs=1, learning_rate=1e-4, meta_dim=4, sigma_data=1.0,
                               provenance=provenance)
    with patch("desisky.training.wandb_utils.wandb") as wandb:
        wandb.run = None
        init_wandb_run(WandbConfig(project="test"), config)
    sent = wandb.init.call_args.kwargs["config"]
    assert sent["provenance"] == {"split_manifest": {"sha256": "abc"}, "counts": {"train": 2}}
    assert "provenance" not in sent["training"]
    assert config.provenance == provenance        # the checkpoint keeps the lists


# ---------------------------------------------------------------------------
# Broadband entry point
# ---------------------------------------------------------------------------

class TestBroadbandEntryPoint:
    def arguments(self, dataset, save_dir):
        return ["--data-path", dataset.metadata_moon, "--split-manifest", dataset.manifest,
                "--epochs", 1, "--batch-size", 8, "--save-dir", save_dir,
                "--run-name", "broadband_test"]

    def test_loaders_hold_the_manifest_exposures(
            self, partitioned_dataset, monkeypatch, tmp_path):
        box = capture_trainer(monkeypatch, train_broadband, "BroadbandTrainer")
        with pytest.raises(Captured):
            run_main(train_broadband, monkeypatch,
                     *self.arguments(partitioned_dataset, tmp_path / "m"))
        table = partitioned_dataset.table.set_index("EXPID")
        expid = partitioned_dataset.table["EXPID"].to_numpy()
        for loader, split in ((box["train"], "train"), (box["validation"], "validation")):
            expected = expid[expected_rows(partitioned_dataset, "eligible_moon_mlp", split)]
            inputs, targets, _ = (t[loader.dataset.indices].numpy()
                                  for t in loader.dataset.dataset.tensors)
            assert np.array_equal(
                inputs, table.loc[expected, train_broadband.INPUT_FEATURES].to_numpy(np.float32))
            assert np.array_equal(
                targets, table.loc[expected, ["V", "g", "r", "z"]].to_numpy(np.float32))
        config = box["config"]
        validation = expid[expected_rows(partitioned_dataset, "eligible_moon_mlp", "validation")]
        assert config.val_expids == validation.tolist() and config.val_split is None
        assert config.provenance["counts"] == {"train": 20, "validation": 5, "reserved_test": 5}
        assert config.provenance["input_features"] == train_broadband.INPUT_FEATURES

    def test_checkpoint_records_the_run_and_loads(
            self, partitioned_dataset, monkeypatch, tmp_path):
        run_main(train_broadband, monkeypatch,
                 *self.arguments(partitioned_dataset, tmp_path / "m"))
        model, meta = load_or_builtin("broadband", path=tmp_path / "m" / "broadband_test.eqx")
        record = meta["provenance"]
        assert record["model"] == "moon_mlp"
        assert record["split_manifest"]["sha256"] == sha256sum(partitioned_dataset.manifest)
        assert record["validation_expids"] == meta["training"]["val_expids"]
        assert meta["training"]["best_validation_epoch"] == 0
        assert model(jnp.ones(6)).shape == (4,)

    def test_an_exposure_missing_from_the_table_stops_the_run(
            self, partitioned_dataset, monkeypatch, tmp_path):
        capture_trainer(monkeypatch, train_broadband, "BroadbandTrainer")
        moon = pd.read_csv(partitioned_dataset.metadata_moon)
        train = partitioned_dataset.manifest_table.query(
            "eligible_moon_mlp and split == 'train'")["EXPID"]
        moon[moon["EXPID"] != train.iloc[0]].to_csv(
            partitioned_dataset.metadata_moon, index=False)
        with pytest.raises(SystemExit, match="not in the table"):
            run_main(train_broadband, monkeypatch,
                     *self.arguments(partitioned_dataset, tmp_path / "m"))
        with pytest.raises(SystemExit, match="requires --data-path"):
            run_main(train_broadband, monkeypatch,
                     "--split-manifest", partitioned_dataset.manifest, "--epochs", 1)
