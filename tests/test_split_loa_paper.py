# SPDX-FileCopyrightText: 2025-present MatthewDowicz <mjdowicz@gmail.com>
#
# SPDX-License-Identifier: MIT

"""
Tests for scripts/split_loa_paper.py on a small synthetic manifest: the
candidate partitions of both methods, the objective and its minimum, the
assignment of exposures to the split of their night, and the files and checks
of the command line.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from desisky.data import sha256sum

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "split_loa_paper.py"
_spec = importlib.util.spec_from_file_location("split_loa_paper", SCRIPT)
split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(split)

ECLIPSE_NIGHTS = split.TRAIN_ONLY_NIGHTS
SMALL = dict(n_candidates=300, n_validation=6, n_test=6)


def make_manifest(n_nights=60, seed=0):
    """A manifest with the columns of sample_manifest.csv.

    Nights hold 1 to 8 exposures of random regime. The two eclipse nights
    are included and their Moon exposures overlap the eclipse.
    """
    rng = np.random.default_rng(seed)
    nights = pd.date_range("2021-10-22", periods=n_nights - 1).strftime("%Y%m%d")
    nights = sorted({*nights.astype(int), *ECLIPSE_NIGHTS})
    assert len(nights) == n_nights

    night = np.repeat(nights, rng.integers(1, 9, size=n_nights))
    regime = rng.choice(["dark", "moon", "twilight", "unassigned"], size=len(night))
    on_eclipse_night = np.isin(night, ECLIPSE_NIGHTS)
    regime[on_eclipse_night] = "moon"
    overlap = on_eclipse_night & (rng.random(len(night)) < 0.8)
    moon = regime == "moon"
    return pd.DataFrame({
        "EXPID": 5000 + np.arange(len(night)),
        "NIGHT": night,
        "source_row": np.arange(len(night)) * 2 + 3,   # not the row number
        "flux_row": np.arange(len(night)),
        "regime": regime,
        "eclipse_overlap": overlap,
        "ECLIPSE_FRAC": np.where(overlap, 0.123456789012345, 0.0),
        "eligible_infovae": True,
        "eligible_dark_ldm": regime == "dark",
        "eligible_moon_ldm": moon & ~overlap,
        "eligible_twilight_ldm": regime == "twilight",
        "eligible_moon_mlp": moon,
        "eligible_ks91": moon & ~overlap & (rng.random(len(night)) < 0.9),
    })


def make_conditions(manifest, seed=1):
    rng = np.random.default_rng(seed)
    table = manifest[["EXPID", "NIGHT"]].copy()
    for column in split.CONDITIONS:
        table[column] = rng.uniform(0.5, 1.0, size=len(table))
    table["V"] = 21.0   # a column the script has no reason to read
    return table


def direct_fractions(manifest, night_splits):
    """Fractions of each objective population, counted exposure by exposure."""
    role = manifest["NIGHT"].map(night_splits.set_index("NIGHT")["split"])
    return {
        name: [float((role[mask] == s).mean()) for s in split.SPLITS]
        for name, mask in split.objective_populations(manifest).items()
    }


def direct_objective(manifest, night_splits):
    fractions = direct_fractions(manifest, night_splits)
    return sum(
        (f - t) ** 2
        for values in fractions.values()
        for f, t in zip(values, split.TARGET_FRACTIONS)
    )


def free_nights(manifest):
    nights = np.sort(manifest["NIGHT"].unique())
    return nights[~np.isin(nights, ECLIPSE_NIGHTS)]


def candidate_night_splits(manifest, validation, test):
    """The night assignment of one candidate, built without the script.

    ``validation`` and ``test`` are positions among the free nights.
    """
    nights = np.sort(manifest["NIGHT"].unique())
    free = free_nights(manifest)
    role = pd.Series("train", index=nights)
    role[free[validation]] = "validation"
    role[free[test]] = "test"
    return pd.DataFrame({"NIGHT": nights, "split": role.to_numpy()})


def shuffle_candidates(n_candidates, seed):
    """Candidates of the shuffle method for the 58 free nights of ``manifest``."""
    return split.shuffle_candidates(58, n_candidates, 6, 6, np.random.default_rng(seed))


def block_candidates(n_candidates, seed):
    """Candidates of the blocks method: 58 free nights in 6 blocks."""
    return split.block_candidates(58, n_candidates, 6, np.random.default_rng(seed))


def move_first_exposure(table):
    """Give the first exposure a split other than that of its night."""
    other = "test" if table.loc[0, "split"] != "test" else "train"
    return table.assign(split=table["split"].where(table.index != 0, other))


@pytest.fixture(scope="module")
def manifest():
    return make_manifest()


@pytest.fixture(scope="module")
def chosen(manifest):
    return split.choose_partition(manifest, seed=42, **SMALL)


@pytest.fixture(scope="module")
def chosen_in_blocks(manifest):
    return split.choose_partition(manifest, method="blocks", seed=42, **SMALL)


class TestCandidates:
    @pytest.mark.parametrize("draw", [shuffle_candidates, block_candidates])
    def test_same_seed_gives_the_same_candidates(self, draw):
        validation, test = draw(50, seed=42)
        again = draw(50, seed=42)
        other = draw(50, seed=43)
        assert np.array_equal(validation, again[0]) and np.array_equal(test, again[1])
        assert not np.array_equal(validation, other[0])
        assert validation.shape == test.shape == (50, 6)
        held_out = np.concatenate([validation, test], axis=1)
        assert all(len(set(row)) == 12 for row in held_out.tolist())
        assert held_out.min() >= 0 and held_out.max() < 58

    def test_shuffle_candidates_are_successive_permutations_of_the_nights(self, manifest):
        free = free_nights(manifest)
        validation, test = shuffle_candidates(20, seed=42)
        rng = np.random.default_rng(42)
        for v, t in zip(validation, test):
            shuffled = rng.permutation(free)
            assert np.array_equal(free[v], shuffled[:6])
            assert np.array_equal(free[t], shuffled[6:12])

    def test_blocks_are_consecutive_and_follow_array_split(self):
        blocks = split.night_blocks(771, 77)
        assert [len(b) for b in blocks] == [11] + [10] * 76
        assert np.array_equal(np.concatenate(blocks), np.arange(771))
        assert [len(b) for b in split.night_blocks(58, 6)] == [10, 10, 10, 10, 9, 9]

    def test_block_candidates_follow_the_written_procedure(self, manifest):
        free = free_nights(manifest)
        validation, test = block_candidates(20, seed=42)
        rng = np.random.default_rng(42)
        for v, t in zip(validation, test):
            for b, block in enumerate(np.array_split(free, 6)):
                first, second = rng.choice(block, size=2, replace=False)
                assert (free[v[b]], free[t[b]]) == (first, second)

    def test_block_candidates_take_one_night_of_each_kind_from_every_block(self):
        validation, test = block_candidates(200, seed=3)
        for b, block in enumerate(split.night_blocks(58, 6)):
            assert np.isin(validation[:, b], block).all()
            assert np.isin(test[:, b], block).all()
            assert (validation[:, b] != test[:, b]).all()

    def test_every_night_of_a_block_is_equally_likely(self):
        validation, test = block_candidates(4000, seed=5)
        for chosen in (validation, test):
            share = np.bincount(chosen.ravel(), minlength=58) / len(chosen)
            sizes = np.concatenate([np.full(len(b), len(b)) for b in split.night_blocks(58, 6)])
            assert np.allclose(share, 1 / sizes, rtol=0, atol=0.03)

    def test_fractions_match_a_direct_count(self, manifest):
        validation, test = shuffle_candidates(25, seed=7)
        nights = np.sort(manifest["NIGHT"].unique())
        populations = split.objective_populations(manifest)
        counts = np.stack([
            manifest.loc[mask, "NIGHT"].value_counts().reindex(nights, fill_value=0)
            for mask in populations.values()
        ], axis=1)
        fractions = split.partition_fractions(
            validation, test, counts[~np.isin(nights, ECLIPSE_NIGHTS)], counts.sum(axis=0),
        )
        values = split.objective(fractions)
        for k in (0, 11, 24):
            night_splits = candidate_night_splits(manifest, validation[k], test[k])
            expected = np.array(list(direct_fractions(manifest, night_splits).values()))
            assert np.allclose(fractions[k], expected, rtol=0, atol=1e-12)
            assert values[k] == pytest.approx(direct_objective(manifest, night_splits))

    def test_objective_is_zero_at_the_targets(self):
        on_target = np.tile(split.TARGET_FRACTIONS, (1, 5, 1))
        assert split.objective(on_target)[0] == 0.0
        shifted = on_target.copy()
        shifted[0, 2] = [0.7, 0.2, 0.1]
        assert split.objective(shifted)[0] == pytest.approx(0.02)


class TestChoice:
    @pytest.mark.parametrize("method, draw", [
        ("shuffle", shuffle_candidates), ("blocks", block_candidates),
    ])
    def test_winner_has_the_smallest_objective(self, manifest, method, draw):
        night_splits, selection = split.choose_partition(
            manifest, method=method, seed=42, **SMALL)
        validation, test = draw(SMALL["n_candidates"], seed=42)
        values = [
            direct_objective(manifest, candidate_night_splits(manifest, v, t))
            for v, t in zip(validation, test)
        ]
        winner = int(np.argmin(values))
        assert selection["method"] == method
        assert selection["winning_candidate"] == winner
        assert selection["objective"] == pytest.approx(values[winner])
        assert selection["objective_over_all_candidates"]["minimum"] == selection["objective"]
        assert selection["rms_deviation_percentage_points"] == pytest.approx(
            100 * np.sqrt(values[winner] / 15))
        expected = candidate_night_splits(manifest, validation[winner], test[winner])
        assert night_splits["NIGHT"].tolist() == expected["NIGHT"].tolist()
        assert night_splits["split"].tolist() == expected["split"].tolist()

    def test_blocks_partition_has_one_night_of_each_kind_in_every_block(
            self, manifest, chosen_in_blocks, chosen):
        night_splits, _ = chosen_in_blocks
        assert night_splits["split"].value_counts().to_dict() == {
            "train": 48, "validation": 6, "test": 6,
        }
        role = night_splits.set_index("NIGHT")["split"]
        assert (role[list(ECLIPSE_NIGHTS)] == "train").all()
        for block in np.array_split(free_nights(manifest), 6):
            assert role[block].value_counts().reindex(
                ["validation", "test"], fill_value=0).tolist() == [1, 1]
        assert night_splits["split"].tolist() != chosen[0]["split"].tolist()

    def test_night_counts_and_eclipse_nights(self, chosen):
        night_splits, _ = chosen
        assert night_splits["split"].value_counts().to_dict() == {
            "train": 48, "validation": 6, "test": 6,
        }
        assert night_splits["NIGHT"].is_monotonic_increasing
        reserved = night_splits[night_splits["NIGHT"].isin(ECLIPSE_NIGHTS)]
        assert reserved["split"].tolist() == ["train", "train"]

    def test_choice_is_reproducible_and_depends_on_the_seed(self, manifest, chosen):
        again, selection = split.choose_partition(manifest, seed=42, **SMALL)
        assert again.equals(chosen[0]) and selection == chosen[1]
        other, _ = split.choose_partition(manifest, seed=43, **SMALL)
        assert other["split"].tolist() != chosen[0]["split"].tolist()

    def test_earliest_candidate_wins_a_tie(self):
        # Every night holds the same exposures, so all candidates are equal.
        nights = sorted({*range(20220101, 20220119), *ECLIPSE_NIGHTS})
        rows = [
            (night, regime) for night in nights
            for regime in ("dark", "moon", "twilight", "unassigned")
        ]
        uniform = pd.DataFrame(rows, columns=["NIGHT", "regime"])
        for regime in ("dark", "moon", "twilight"):
            uniform[f"eligible_{regime}_ldm"] = uniform["regime"] == regime
        _, selection = split.choose_partition(
            uniform, seed=42, n_candidates=40, n_validation=2, n_test=2,
        )
        assert selection["winning_candidate"] == 0
        assert selection["candidates_with_the_same_objective"] == 40

    def test_exposures_take_the_split_of_their_night(self, manifest, chosen):
        night_splits, _ = chosen
        assigned = split.assign_exposures(manifest, night_splits)
        assert list(assigned.columns) == [*manifest.columns, "split"]
        pd.testing.assert_frame_equal(assigned.drop(columns="split"), manifest)
        assert (assigned.groupby("NIGHT")["split"].nunique() == 1).all()
        lookup = dict(zip(night_splits["NIGHT"], night_splits["split"]))
        assert assigned["split"].tolist() == [lookup[n] for n in manifest["NIGHT"]]

    def test_impossible_requests_are_errors(self, manifest):
        without_eclipse = manifest[manifest["NIGHT"] != ECLIPSE_NIGHTS[0]]
        with pytest.raises(split.SplitError, match="train-only"):
            split.choose_partition(without_eclipse, **SMALL)
        with pytest.raises(split.SplitError, match="nights cannot provide"):
            split.choose_partition(manifest, n_candidates=10, n_validation=29, n_test=29)
        no_twilight = manifest.assign(eligible_twilight_ldm=False)
        with pytest.raises(split.SplitError, match="without exposures"):
            split.choose_partition(no_twilight, **SMALL)
        with pytest.raises(split.SplitError, match="unknown method"):
            split.choose_partition(manifest, method="months", **SMALL)
        with pytest.raises(split.SplitError, match="from each block"):
            split.choose_partition(
                manifest, method="blocks", n_candidates=10, n_validation=6, n_test=5)


class TestBalance:
    def test_diagnostics_match_direct_values(self, manifest, chosen):
        assigned = split.assign_exposures(manifest, chosen[0])
        conditions = make_conditions(manifest)
        balance = split.balance_table(assigned, conditions)
        assert list(balance.columns) == [
            "diagnostic", "population", "variable", "statistic", *split.SPLITS,
        ]
        assert set(balance["diagnostic"]) == {
            "counts", "calendar", "conditions", "ks91_transparency",
        }

        def row(diagnostic, population, variable, statistic):
            found = balance[
                (balance["diagnostic"] == diagnostic) & (balance["population"] == population)
                & (balance["variable"] == variable) & (balance["statistic"] == statistic)
            ]
            assert len(found) == 1
            return found.iloc[0]

        test_rows = (assigned["split"] == "test").to_numpy()
        moon = (assigned["regime"] == "moon").to_numpy()
        assert row("counts", "master", "", "exposures")["test"] == test_rows.sum()
        assert row("counts", "moon_ldm", "", "nights")["test"] == (
            assigned.loc[test_rows & assigned["eligible_moon_ldm"], "NIGHT"].nunique()
        )
        assert row("conditions", "moon", "MOONSEP", "p50")["test"] == pytest.approx(
            np.median(conditions.loc[moon & test_rows, "MOONSEP"])
        )
        assert row("conditions", "moon", "MOONSEP", "n")["test"] == (moon & test_rows).sum()
        ks91 = assigned["eligible_ks91"].to_numpy()
        clear = (conditions["TRANSPARENCY_GFA"] >= 0.9).to_numpy()
        low, high = "TRANSPARENCY_GFA < 0.9", "TRANSPARENCY_GFA >= 0.9"
        for name in split.SPLITS:
            in_split = (assigned["split"] == name).to_numpy()
            assert row("ks91_transparency", "ks91", high, "exposures")[name] == (
                ks91 & clear & in_split).sum()
            assert row("ks91_transparency", "ks91", low, "exposures")[name] == (
                ks91 & ~clear & in_split).sum()
        years = balance[
            (balance["diagnostic"] == "calendar") & (balance["population"] == "master")
            & balance["variable"].str.startswith("year ") & (balance["statistic"] == "exposures")
        ]
        assert years[list(split.SPLITS)].to_numpy().sum() == len(assigned)


class TestCommandLine:
    @pytest.fixture
    def dataset(self, tmp_path, manifest, monkeypatch):
        directory = tmp_path / "dataset"
        directory.mkdir()
        manifest.to_csv(directory / "sample_manifest.csv", index=False)
        make_conditions(manifest).to_csv(directory / "metadata_clean.csv", index=False)
        (directory / "preparation_summary.json").write_text(json.dumps({
            "dataset_version": "synthetic",
            "outputs": {
                name: {"sha256": sha256sum(directory / name)}
                for name in ("sample_manifest.csv", "metadata_clean.csv")
            },
        }))
        monkeypatch.setattr(split, "N_CANDIDATES", SMALL["n_candidates"])
        monkeypatch.setattr(split, "N_VALIDATION_NIGHTS", SMALL["n_validation"])
        monkeypatch.setattr(split, "N_TEST_NIGHTS", SMALL["n_test"])
        monkeypatch.setattr(split, "EXPECTED", {
            "exposures": len(manifest), "nights": manifest["NIGHT"].nunique(),
        })
        return directory

    def run(self, dataset, out, *extra):
        return split.main(["--dataset-dir", str(dataset), "--output-dir", str(out), *extra])

    def test_writes_a_checked_partition(self, dataset, tmp_path, manifest, chosen):
        out = tmp_path / "splits"
        self.run(dataset, out)
        assert sorted(p.name for p in out.iterdir()) == [
            "balance.csv", "night_splits.csv", "split_manifest.csv", "split_summary.json",
        ]
        nights = pd.read_csv(out / "night_splits.csv")
        assert nights["split"].tolist() == chosen[0]["split"].tolist()

        # Every line of the manifest is kept as written, with the split appended.
        before = (dataset / "sample_manifest.csv").read_text().splitlines()
        after = (out / "split_manifest.csv").read_text().splitlines()
        assert after[0] == before[0] + ",split"
        lookup = dict(zip(nights["NIGHT"], nights["split"]))
        assert after[1:] == [
            f"{line},{lookup[night]}" for line, night in zip(before[1:], manifest["NIGHT"])
        ]

        summary = json.loads((out / "split_summary.json").read_text())
        for name, record in summary["outputs"].items():
            assert record["sha256"] == sha256sum(out / name)
        assert summary["inputs"]["sample_manifest.csv"]["sha256"] == sha256sum(
            dataset / "sample_manifest.csv")
        assert summary["split_version"] == "loa-paper-splits-v1"
        assert summary["method"]["name"] == summary["selection"]["method"] == "shuffle"
        assert summary["selection"]["seed"] == 42
        assert summary["selection"]["winning_candidate"] == chosen[1]["winning_candidate"]
        assert summary["method"]["night_counts"] == {"train": 48, "validation": 6, "test": 6}
        assert summary["eclipse"]["eclipse_overlap_exposures"]["validation"] == 0
        assert summary["eclipse"]["eclipse_overlap_exposures"]["test"] == 0
        assert summary["integrity"] and all(c["passed"] for c in summary["integrity"])
        assert sum(
            summary["counts"]["master"][name]["exposures"] for name in split.SPLITS
        ) == len(manifest)

    def test_blocks_method_writes_a_checked_partition(
            self, dataset, tmp_path, manifest, chosen_in_blocks):
        out = tmp_path / "splits"
        self.run(dataset, out, "--method", "blocks")
        nights = pd.read_csv(out / "night_splits.csv")
        assert nights["split"].tolist() == chosen_in_blocks[0]["split"].tolist()
        role = nights.set_index("NIGHT")["split"]
        for block in np.array_split(free_nights(manifest), 6):
            assert (role[block] == "validation").sum() == 1
            assert (role[block] == "test").sum() == 1

        summary = json.loads((out / "split_summary.json").read_text())
        assert summary["split_version"] == "loa-paper-splits-v2"
        assert summary["method"]["name"] == summary["selection"]["method"] == "blocks"
        assert "array_split" in summary["method"]["candidate"]
        assert summary["method"]["night_counts"] == {"train": 48, "validation": 6, "test": 6}
        checks = [c["check"] for c in summary["integrity"]]
        assert any("every block of consecutive nights" in c for c in checks)
        assert all(c["passed"] for c in summary["integrity"])

    @pytest.mark.parametrize("method", ["shuffle", "blocks"])
    def test_same_seed_reproduces_the_files_and_another_seed_does_not(
            self, dataset, tmp_path, method):
        for name, extra in [("a", []), ("b", []), ("c", ["--seed", "7"])]:
            self.run(dataset, tmp_path / name, "--method", method, *extra)
        for file in ("night_splits.csv", "split_manifest.csv", "balance.csv"):
            assert sha256sum(tmp_path / "a" / file) == sha256sum(tmp_path / "b" / file)
        assert sha256sum(tmp_path / "a" / "night_splits.csv") != sha256sum(
            tmp_path / "c" / "night_splits.csv")

    def test_refuses_to_overwrite(self, dataset, tmp_path):
        out = tmp_path / "splits"
        self.run(dataset, out)
        before = sha256sum(out / "night_splits.csv")
        with pytest.raises(split.SplitError, match="already holds"):
            self.run(dataset, out, "--seed", "7")
        assert sha256sum(out / "night_splits.csv") == before

    def test_rejects_a_manifest_that_is_not_the_one_prepared(self, dataset, tmp_path):
        path = dataset / "sample_manifest.csv"
        path.write_text(path.read_text().replace("unassigned", "dark", 1))
        with pytest.raises(split.SplitError, match="differs from the file"):
            self.run(dataset, tmp_path / "splits")
        assert not (tmp_path / "splits").exists()

    def test_rejects_an_unexpected_number_of_nights(self, dataset, tmp_path, monkeypatch):
        monkeypatch.setattr(split, "EXPECTED", {"exposures": 1, "nights": 1})
        with pytest.raises(split.SplitError, match="expected"):
            self.run(dataset, tmp_path / "splits")

    @pytest.mark.parametrize("damage, message", [
        (move_first_exposure, "assignment of its night"),
        (lambda t: t.assign(flux_row=t["flux_row"][::-1].to_numpy()), "columns changed"),
        (lambda t: t.assign(eligible_ks91=True), "columns changed"),
        (lambda t: t.iloc[:-1], "EXPID"),
    ], ids=["one exposure moved", "flux_row reordered", "eligibility changed", "row dropped"])
    def test_checks_catch_a_damaged_manifest(self, dataset, tmp_path, manifest, damage, message):
        out = tmp_path / "splits"
        self.run(dataset, out)
        table = pd.read_csv(out / "split_manifest.csv")
        damage(table).to_csv(out / "split_manifest.csv", index=False)
        arguments = dict(method="shuffle", seed=42, train_only=ECLIPSE_NIGHTS, **SMALL)
        with pytest.raises(split.SplitError, match=message):
            split.verify_partition(out, split.read_table(dataset / "sample_manifest.csv"),
                                   arguments)

    def test_checks_catch_a_night_in_the_wrong_split(self, dataset, tmp_path):
        out = tmp_path / "splits"
        self.run(dataset, out)
        nights = pd.read_csv(out / "night_splits.csv")
        nights.loc[nights["NIGHT"] == ECLIPSE_NIGHTS[0], "split"] = "test"
        nights.to_csv(out / "night_splits.csv", index=False)
        arguments = dict(method="shuffle", seed=42, train_only=ECLIPSE_NIGHTS, **SMALL)
        with pytest.raises(split.SplitError):
            split.verify_partition(out, split.read_table(dataset / "sample_manifest.csv"),
                                   arguments)

    def test_checks_catch_a_block_without_a_validation_night(self, dataset, tmp_path, manifest):
        out = tmp_path / "splits"
        self.run(dataset, out, "--method", "blocks")
        nights = pd.read_csv(out / "night_splits.csv")
        role = nights.set_index("NIGHT")["split"]
        first, second = np.array_split(free_nights(manifest), 6)[:2]
        # Move the validation night of the first block into the second block,
        # in both files, so that only the block structure is wrong.
        moved = role[first][role[first] == "validation"].index[0]
        target = role[second][role[second] == "train"].index[0]
        role[moved], role[target] = "train", "validation"
        role.reset_index().to_csv(out / "night_splits.csv", index=False)
        table = pd.read_csv(out / "split_manifest.csv")
        table.assign(split=table["NIGHT"].map(role)).to_csv(
            out / "split_manifest.csv", index=False)
        arguments = dict(method="blocks", seed=42, train_only=ECLIPSE_NIGHTS, **SMALL)
        with pytest.raises(split.SplitError, match="every block of consecutive nights"):
            split.verify_partition(out, split.read_table(dataset / "sample_manifest.csv"),
                                   arguments)
