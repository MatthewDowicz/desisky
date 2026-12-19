#!/usr/bin/env python
"""Standalone VAE training script for NERSC Perlmutter A100s.

Works around a CUDA graph capture bug on Perlmutter A100s where
re-execution of a cached JIT'd program with different input buffers
fails.  The workaround:
  1. Single GPU (CUDA_VISIBLE_DEVICES=0)
  2. Disable XLA autotuner (--xla_gpu_autotune_level=0)
  3. Pre-load all data to GPU as one JAX array
  4. Use jax.lax.dynamic_slice inside the JIT'd function for batching
  5. Pass batch index as jnp.array (dynamic, not static) to avoid recompilation

Every batch therefore has the same shape. So that no observation is dropped,
the data are padded with zero rows to a whole number of batches and each row
carries a weight: 1 for an observation, 0 for padding. The loss is the
weighted InfoVAE loss, so the padding affects neither the reconstruction, KL
and MMD terms nor the gradient, and epoch metrics are means over the
observations.

This script mirrors the full feature set of ``desisky-train-vae`` (wandb
visualizations, loss component tracking, sky condition classification,
custom data paths, etc.) but uses the dynamic_slice pattern instead of
DataLoader batching.

Usage:
    CUDA_VISIBLE_DEVICES=0 XLA_FLAGS="--xla_gpu_autotune_level=0" \\
        python scripts/nersc_train_vae.py --epochs 100

    CUDA_VISIBLE_DEVICES=0 XLA_FLAGS="--xla_gpu_autotune_level=0" \\
        python scripts/nersc_train_vae.py --epochs 100 --wandb

With ``--split-manifest`` the training and validation exposures come from a
fixed partition shared with the other models instead of ``--val-split``:

    CUDA_VISIBLE_DEVICES=0 XLA_FLAGS="--xla_gpu_autotune_level=0" \\
        python scripts/nersc_train_vae.py --epochs 100 \\
        --data-path flux_clean.npz --metadata-path metadata_clean.csv \\
        --split-manifest split_manifest.csv
"""
import os
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
import optax

from desisky.models.vae import make_SkyVAE
from desisky.training.vae_losses import vae_loss_infovae, default_kernel_sigma
from desisky.data import SkySpecVAC
from desisky.io import save

# ---------------------------------------------------------------------------
# Module-level globals captured by make_step (set by main via `global`).
# Using module globals avoids recompilation on A100s.
# ---------------------------------------------------------------------------
_opt = None
_ks = None
_beta = None
_lam = None
_bs = None


@eqx.filter_jit
def make_step(model, opt_state, data, weights, batch_idx, key):
    x = jax.lax.dynamic_slice(data, (batch_idx * _bs, 0), (_bs, data.shape[1]))
    w = jax.lax.dynamic_slice(weights, (batch_idx * _bs,), (_bs,))
    (loss, aux), grads = eqx.filter_value_and_grad(vae_loss_infovae, has_aux=True)(
        model, x=x, key=key, beta=_beta, lam=_lam, kernel_sigma=_ks, weights=w,
    )
    updates, opt_state = _opt.update(grads, opt_state, model)
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss, aux


# ---------------------------------------------------------------------------
# Fixed-size batches without dropping observations
# ---------------------------------------------------------------------------
def pad_to_batches(n_rows, n_columns, batch_size, dtype=np.float32):
    """Buffers for ``n_rows`` observations in batches of ``batch_size``.

    Returns
    -------
    padded : np.ndarray, shape (n_batches * batch_size, n_columns)
        Zeros. The observations go in the first ``n_rows`` rows.
    weights : np.ndarray, shape (n_batches * batch_size,)
        1 for the first ``n_rows`` rows and 0 for the padding.
    counts : np.ndarray, shape (n_batches,)
        Number of observations in each batch.
    """
    n_batches = -(-n_rows // batch_size)
    padded = np.zeros((n_batches * batch_size, n_columns), dtype=dtype)
    weights = np.zeros(n_batches * batch_size, dtype=np.float32)
    weights[:n_rows] = 1.0
    counts = weights.reshape(n_batches, batch_size).sum(axis=1).astype(int)
    return padded, weights, counts


# ---------------------------------------------------------------------------
# Sky condition classification (same as CLI)
# ---------------------------------------------------------------------------
def classify_sky_condition(metadata):
    """Classify each exposure as dark, moon, twilight, or other."""
    conditions = np.full(len(metadata), "other", dtype=object)
    conditions[(metadata["SUNALT"] < -20) & (metadata["MOONALT"] < -5)] = "dark"
    conditions[
        (metadata["SUNALT"] < -20)
        & (metadata["MOONALT"] > 5)
        & (metadata["MOONFRAC"] > 0.5)
        & (metadata["MOONSEP"] <= 90)
    ] = "moon"
    conditions[(metadata["SUNALT"] > -20) & (metadata["MOONALT"] <= -5)] = "twilight"
    return conditions


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(model, val_data, val_weights, counts, bs, in_channels, key):
    """Evaluate the model on the validation data.

    ``val_data`` is padded to whole batches and ``val_weights`` marks the
    observations. Each batch loss is a mean over its observations and the
    result is the mean over all observations, so every one counts once.
    """
    total_loss = 0.0
    total_recon = 0.0
    total_kl = 0.0
    total_mmd = 0.0
    n = 0
    for i, n_obs in enumerate(counts):
        key, subkey = jr.split(key)
        x = jax.lax.dynamic_slice(val_data, (jnp.array(i) * bs, 0), (bs, in_channels))
        w = jax.lax.dynamic_slice(val_weights, (jnp.array(i) * bs,), (bs,))
        loss_i, aux_i = vae_loss_infovae(
            model, x, subkey, beta=_beta, lam=_lam, kernel_sigma=_ks, weights=w,
        )
        total_loss += float(loss_i) * n_obs
        total_recon += float(aux_i["recon"]) * n_obs
        total_kl += float(aux_i["kl_weighted"]) * n_obs
        total_mmd += float(aux_i["mmd_weighted"]) * n_obs
        n += n_obs
    return {
        "loss": total_loss / n,
        "recon": total_recon / n,
        "kl": total_kl / n,
        "mmd": total_mmd / n,
    }


# ---------------------------------------------------------------------------
# CLI arguments
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Train VAE on NERSC Perlmutter (CUDA graph workaround)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Training schedule
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--validate-every", type=int, default=1)
    # InfoVAE hyperparameters
    p.add_argument("--latent-dim", type=int, default=8)
    p.add_argument("--beta", type=float, default=1e-3, help="KL weight")
    p.add_argument("--lam", type=float, default=4.0, help="Total regularization weight")
    p.add_argument("--kernel-sigma", type=str, default="auto",
                    help="RBF bandwidth for MMD ('auto' or float)")
    p.add_argument("--clip-gradients", action="store_true")
    # Data
    p.add_argument("--data-path", type=str, default=None,
                    help="Path to user .npz (required key: flux (N,7781)). "
                         "Default: full DESI SkySpecVAC")
    p.add_argument("--metadata-path", type=str, default=None,
                    help="Path to CSV with metadata (SUNALT, MOONALT, etc.) for "
                         "sky condition classification in wandb visualizations. "
                         "Rows must align with --data-path flux.")
    p.add_argument("--split-manifest", type=str, default=None,
                    help="Split manifest (CSV) holding the fixed "
                         "train/validation/test partition shared by all "
                         "models. When given, no random split is drawn: the "
                         "exposures are matched by EXPID, the InfoVAE "
                         "eligibility flag is applied, and the reserved test "
                         "exposures are never loaded. Requires --data-path "
                         "and --metadata-path")
    # Checkpointing
    p.add_argument("--run-name", type=str, default="vae_nersc")
    p.add_argument("--save-dir", type=str, default=None)
    p.add_argument("--no-save", action="store_true",
                    help="Don't save checkpoints (useful for sweeps/testing)")
    # wandb
    p.add_argument("--wandb", action="store_true", help="Enable wandb tracking")
    p.add_argument("--wandb-project", type=str, default="desisky-vae")
    p.add_argument("--wandb-entity", type=str, default=None)
    p.add_argument("--wandb-tags", type=str, default="")
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--viz-every", type=int, default=10)
    # Other
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--print-every", type=int, default=10)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    global _opt, _ks, _beta, _lam, _bs
    args = parse_args()

    print("=" * 80)
    print("DESI SkyVAE Training — NERSC Perlmutter")
    print("=" * 80)
    print(f"JAX devices: {jax.devices()}")
    print(f"XLA_FLAGS: {os.environ.get('XLA_FLAGS', 'NOT SET')}")

    # [1/5] Load Data
    print("\n[1/5] Loading sky spectra...")
    partitioned = None
    if args.split_manifest:
        if not (args.data_path and args.metadata_path):
            sys.exit("--split-manifest requires --data-path and --metadata-path")
        from desisky.data import SplitManifestError
        from desisky.data._manifest import load_partitioned_data
        try:
            partitioned = load_partitioned_data(
                args.split_manifest, "infovae", args.data_path, args.metadata_path)
        except SplitManifestError as error:
            sys.exit(f"Error: {error}")
        # The wavelength grid is only needed for the wandb figures.
        wavelength = None
        if args.wandb:
            vac = SkySpecVAC(version="v1.0", download=True, exclude_known_bad=False)
            wavelength, _, _ = vac.load()
        flux = partitioned.train_flux
        metadata = None
        print(f"  Loaded the InfoVAE exposures of {args.split_manifest}")
    elif args.data_path:
        data = np.load(args.data_path)
        flux = data["flux"]
        # Only need wavelength grid — skip quality filter to avoid duplicate
        # message (user data is expected to be pre-filtered)
        vac = SkySpecVAC(version="v1.0", download=True, exclude_known_bad=False)
        wavelength, _, _ = vac.load()
        print(f"  Loaded user data: {flux.shape[0]:,} spectra from {args.data_path}")

        if args.metadata_path:
            import pandas as pd
            metadata = pd.read_csv(args.metadata_path)
            print(f"  Loaded metadata: {len(metadata):,} rows from {args.metadata_path}")
            if len(metadata) != len(flux):
                print(f"  Warning: metadata rows ({len(metadata)}) != flux rows ({len(flux)}), disabling sky conditions")
                metadata = None
        else:
            metadata = None
    else:
        vac = SkySpecVAC(version="v1.0", download=True)
        wavelength, flux, metadata = vac.load()
        print(f"  Loaded {len(flux):,} spectra from DESI SkySpecVAC")

    in_channels = flux.shape[1]

    # [2/5] Create Train/Validation Split
    # ``test_flux`` and ``test_data`` hold the validation exposures: they are
    # used for checkpoint selection and for the training diagnostics.
    rng = np.random.default_rng(args.seed)
    provenance = None
    if partitioned is not None:
        print("\n[2/5] Taking the train/validation partition from the split manifest...")
        from desisky.data._manifest import run_provenance
        selection = partitioned.selection
        train_flux = partitioned.train_flux.astype(np.float32, copy=False)
        test_flux = partitioned.validation_flux.astype(np.float32, copy=False)
        test_conditions = classify_sky_condition(partitioned.validation_metadata)
        val_expids = [int(e) for e in selection.validation_expids]
        print(f"  Reserved test (not loaded): {selection.n_test:,}")
        provenance = run_provenance(
            selection, partitioned.dataset, seed=args.seed,
            batch_size=args.batch_size, preprocessing=None,
        )
    else:
        # Classify sky conditions (for latent corner coloring during wandb)
        test_conditions = None
        if metadata is not None:
            test_conditions = classify_sky_condition(metadata)

        print("\n[2/5] Creating train/test split...")
        perm = rng.permutation(len(flux))
        n_test = int(args.val_split * len(flux))
        train_idx = perm[: len(flux) - n_test]
        test_idx = perm[len(flux) - n_test :]

        # Record the held-out EXPIDs in the checkpoint (as the LDM trainer does) so the
        # validation set can be rebuilt later with desisky.data.get_validation_mask.
        val_expids = None
        if metadata is not None and "EXPID" in metadata.columns:
            val_expids = metadata["EXPID"].iloc[test_idx].astype(int).tolist()
            print(f"  Storing {len(val_expids):,} validation EXPIDs in checkpoint metadata")
        else:
            print("  Warning: no metadata with EXPID; the validation split will not be "
                  "recoverable from the checkpoint")

        train_flux = flux[train_idx].astype(np.float32)
        test_flux = flux[test_idx].astype(np.float32)
        if test_conditions is not None:
            test_conditions = test_conditions[test_idx]

    # Pad to whole batches for dynamic_slice. Every observation is kept; the
    # zero rows added to the final batch have weight 0 in the loss.
    bs = args.batch_size
    n_train, n_val = len(train_flux), len(test_flux)
    train_buffer, train_w, train_counts = pad_to_batches(n_train, in_channels, bs)
    val_buffer, val_w, val_counts = pad_to_batches(n_val, in_channels, bs)
    val_buffer[:n_val] = test_flux
    train_weights = jnp.asarray(train_w)
    test_data = jnp.asarray(val_buffer)
    test_weights = jnp.asarray(val_w)
    del val_buffer
    print(f"  Train: {n_train:,} ({len(train_counts)} batches, last has "
          f"{train_counts[-1]}) | Validation: {n_val:,} ({len(val_counts)} "
          f"batches, last has {val_counts[-1]})")

    # [3/5] Initialize Model
    print("\n[3/5] Initializing SkyVAE...")
    model = make_SkyVAE(
        in_channels=in_channels, latent_dim=args.latent_dim, key=jr.PRNGKey(args.seed),
    )
    print(f"  Architecture: in_channels={in_channels}, latent_dim={args.latent_dim}")

    # [4/5] Set up optimizer and globals
    print("\n[4/5] Configuring optimizer...")
    kernel_sigma = args.kernel_sigma
    if kernel_sigma == "auto":
        kernel_sigma = default_kernel_sigma(args.latent_dim)
    else:
        kernel_sigma = float(kernel_sigma)

    if args.clip_gradients:
        _opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.learning_rate))
    else:
        _opt = optax.adam(args.learning_rate)
    _ks = kernel_sigma
    _beta = args.beta
    _lam = args.lam
    _bs = bs
    opt_state = _opt.init(eqx.filter(model, eqx.is_array))

    # [5/5] wandb setup
    use_wandb = args.wandb
    if use_wandb:
        import wandb
        tags = [t.strip() for t in args.wandb_tags.split(",") if t.strip()] + ["vae", "nersc"]
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=vars(args),
            tags=tags,
        )
        run_name = args.run_name if args.run_name != "vae_nersc" else wandb.run.name
        wandb.define_metric("epoch")
        wandb.define_metric("*", step_metric="epoch")
        print(f"  wandb run: {wandb.run.url}")
    else:
        run_name = args.run_name

    # Training loop
    print(f"\n[5/5] Training for {args.epochs} epochs...")
    key = jr.PRNGKey(args.seed)
    best_test_loss = float("inf")
    best_epoch = -1

    try:
        for epoch in range(args.epochs):
            # Shuffle training data each epoch (CPU → GPU). All observations
            # are used; the padding stays at the end of the final batch.
            train_buffer[:n_train] = train_flux[rng.permutation(n_train)]
            train_data = jnp.asarray(train_buffer)

            # --- Train ---
            epoch_loss = 0.0
            epoch_recon = 0.0
            epoch_kl = 0.0
            epoch_mmd = 0.0
            for i, n_obs in enumerate(train_counts):
                key, subkey = jr.split(key)
                model, opt_state, loss_val, aux = make_step(
                    model, opt_state, train_data, train_weights, jnp.array(i), subkey,
                )
                epoch_loss += float(loss_val) * n_obs
                epoch_recon += float(aux["recon"]) * n_obs
                epoch_kl += float(aux["kl_weighted"]) * n_obs
                epoch_mmd += float(aux["mmd_weighted"]) * n_obs
            epoch_loss /= n_train
            epoch_recon /= n_train
            epoch_kl /= n_train
            epoch_mmd /= n_train

            # --- Validate ---
            test_metrics = None
            if epoch % args.validate_every == 0:
                key, eval_key = jr.split(key)
                test_metrics = evaluate(
                    model, test_data, test_weights, val_counts, bs, in_channels, eval_key)

                improved = ""
                if test_metrics["loss"] < best_test_loss:
                    best_test_loss = test_metrics["loss"]
                    best_epoch = epoch
                    improved = " *"

                    # Save checkpoint
                    if not args.no_save:
                        save_dir = Path(args.save_dir) if args.save_dir else (
                            Path.home() / ".cache" / "desisky" / "saved_models" / "vae"
                        )
                        save_dir.mkdir(parents=True, exist_ok=True)
                        save_path = save_dir / f"{run_name}.eqx"
                        save(save_path, model, {
                            "schema": 1,
                            "arch": {"in_channels": in_channels, "latent_dim": args.latent_dim},
                            "training": {
                                "date": datetime.now().isoformat(),
                                "epoch": epoch,
                                # Written when the validation loss improves.
                                "best_validation_epoch": epoch,
                                "train_loss": epoch_loss,
                                "test_loss": test_metrics["loss"],
                                "test_recon": test_metrics["recon"],
                                "test_kl": test_metrics["kl"],
                                "test_mmd": test_metrics["mmd"],
                                "beta": args.beta,
                                "lam": args.lam,
                                "learning_rate": args.learning_rate,
                                "kernel_sigma": float(_ks),
                                "seed": args.seed,
                                "batch_size": bs,
                                "epochs": args.epochs,
                                "clip_gradients": args.clip_gradients,
                                "val_split": None if partitioned is not None else args.val_split,
                                # same location as LDM / broadband checkpoints
                                **({"val_expids": val_expids} if val_expids is not None else {}),
                            },
                            **({"provenance": provenance} if provenance is not None else {}),
                        })

                # Print progress
                if epoch % args.print_every == 0:
                    print(
                        f"Epoch {epoch:4d}/{args.epochs} | "
                        f"Train: {epoch_loss:.6f} (R:{epoch_recon:.4f} KL:{epoch_kl:.4f} MMD:{epoch_mmd:.4f}) | "
                        f"Val: {test_metrics['loss']:.6f} (R:{test_metrics['recon']:.4f}) | "
                        f"Best: {best_test_loss:.6f} (ep {best_epoch}){improved}"
                    )

            elif epoch % args.print_every == 0:
                print(
                    f"Epoch {epoch:4d}/{args.epochs} | "
                    f"Train: {epoch_loss:.6f} (R:{epoch_recon:.4f} KL:{epoch_kl:.4f} MMD:{epoch_mmd:.4f})"
                )

            # --- wandb logging ---
            if use_wandb:
                import wandb
                import matplotlib.pyplot as plt
                log_dict = {
                    "train/loss": epoch_loss,
                    "train/recon": epoch_recon,
                    "train/kl": epoch_kl,
                    "train/mmd": epoch_mmd,
                    "train/loss_z": epoch_kl + epoch_mmd,
                    "epoch": epoch,
                }
                if test_metrics is not None:
                    log_dict.update({
                        "val/loss": test_metrics["loss"],
                        "val/recon": test_metrics["recon"],
                        "val/kl": test_metrics["kl"],
                        "val/mmd": test_metrics["mmd"],
                        "val/loss_z": test_metrics["kl"] + test_metrics["mmd"],
                    })

                # Add visualizations to the same log call (avoids step conflicts)
                if epoch % args.viz_every == 0:
                    try:
                        from desisky.visualization import (
                            plot_vae_reconstructions,
                            plot_latent_corner,
                            plot_broadband_cdfs,
                            plot_airglow_cdfs,
                        )
                        wl_np = np.array(wavelength)
                        viz_key = jr.PRNGKey(epoch)

                        # 1. Reconstruction plot
                        test_batch = jnp.array(test_flux[:5])
                        result = model(test_batch, viz_key)
                        fig_recon = plot_vae_reconstructions(
                            np.array(test_batch), np.array(result["output"]), wl_np, n_samples=5,
                        )
                        log_dict["viz/reconstructions"] = wandb.Image(fig_recon)
                        plt.close(fig_recon)

                        # 2. Latent corner plot colored by sky condition
                        enc_result = model(jnp.array(test_flux), jr.PRNGKey(epoch + 1))
                        latents = np.array(enc_result["latent"])
                        fig_corner = plot_latent_corner(
                            latents,
                            labels=[f"z{i}" for i in range(latents.shape[1])],
                            sky_conditions=test_conditions,
                            condition_names=["dark", "moon", "other", "twilight"],
                        )
                        log_dict["viz/latent_corner"] = wandb.Image(fig_corner)
                        plt.close(fig_corner)

                        # 3. Broadband CDFs
                        cdf_result = model(jnp.array(test_flux), jr.PRNGKey(epoch + 2))
                        real_spectra = np.array(test_flux)
                        recon_spectra = np.array(cdf_result["output"])
                        bb_results = plot_broadband_cdfs(wl_np, real_spectra, recon_spectra)
                        for band_name, (fig, emd) in bb_results.items():
                            log_dict[f"viz/{band_name}"] = wandb.Image(fig)
                            plt.close(fig)

                        # 4. Airglow CDFs
                        ag_results = plot_airglow_cdfs(wl_np, real_spectra, recon_spectra)
                        for line_name, (fig, emd) in ag_results.items():
                            safe_name = line_name.replace(" ", "_").replace("(", "-").replace(")", "-")
                            log_dict[f"viz/{safe_name}"] = wandb.Image(fig)
                            plt.close(fig)

                    except Exception as e:
                        print(f"  Warning: viz failed at epoch {epoch}: {e}")

                if epoch % args.log_every == 0:
                    wandb.log(log_dict)

        print(f"\nDone. Best validation loss: {best_test_loss:.6f} (epoch {best_epoch})")

    except KeyboardInterrupt:
        print(f"\n\nTraining interrupted at epoch {epoch}.")
        print(f"Best validation loss so far: {best_test_loss:.6f} (epoch {best_epoch})")

    finally:
        if use_wandb:
            import wandb
            if wandb.run is not None:
                print(f"  wandb run: {wandb.run.url}")
            wandb.finish()


if __name__ == "__main__":
    main()
