#!/usr/bin/env python
"""Assign every observing night of the Loa paper dataset to one partition.

Reads the dataset written by ``prepare_loa_paper.py`` and gives each night
exactly one role: train, validation or test. Every exposure takes the role of
its night, so all models share one partition; the sample of a model in a
partition is its eligibility flag within that partition.

Usage:
    python scripts/split_loa_paper.py --method blocks \
        --dataset-dir training_data/loa_paper_v1 \
        --output-dir training_data/loa_paper_splits_v2

Outputs:
    night_splits.csv     NIGHT, split
    split_manifest.csv   sample_manifest.csv with a ``split`` column added
    balance.csv          counts, calendar coverage and observing conditions
                         of the three partitions, side by side
    split_summary.json   inputs, hashes, method, counts and integrity checks

Method:
    1. The nights in ``TRAIN_ONLY_NIGHTS`` (the two lunar eclipses) are
       assigned to train.
    2. ``N_CANDIDATES`` candidate partitions of the remaining nights, taken
       in ascending order, are drawn from one
       ``numpy.random.default_rng(seed)``:

       ``--method blocks`` (partition v2)
           The nights are cut into ``N_VALIDATION_NIGHTS`` consecutive blocks
           with ``numpy.array_split``. For each candidate in turn and each
           block in turn, ``rng.choice(block, size=2, replace=False)`` draws
           two nights: the first is validation, the second is test. Held-out
           nights are therefore spread evenly through the survey.
       ``--method shuffle`` (partition v1, the default)
           Candidate k is the k-th successive ``rng.permutation`` of the
           nights: its first ``N_VALIDATION_NIGHTS`` nights are validation,
           the next ``N_TEST_NIGHTS`` are test.

       All other nights are train.
    3. For each candidate, f(p, s) is the fraction of the exposures of
       population p that fall in partition s, for the five populations
       returned by ``objective_populations``. The candidate with the smallest

           J = sum over p and s of (f(p, s) - t_s)**2,   t = (0.8, 0.1, 0.1)

       is selected; the earliest one if several are equal.

Only exposure counts per night enter the selection. Observing conditions are
read afterwards, for ``balance.csv`` alone, and never change the partition.

The script does not write into a directory that already holds a partition.
``split_summary.json`` is written last, after the files on disk have been
read back and checked, so a directory without it is incomplete.
"""
import argparse
import json
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from desisky.data import sha256sum

# How the candidate partitions are drawn, and the partition each method made.
METHODS = {
    "shuffle": {
        "version": "loa-paper-splits-v1",
        "candidate": (
            "the k-th successive rng.permutation of the free nights in "
            "ascending order: first validation, then test, the rest train"
        ),
    },
    "blocks": {
        "version": "loa-paper-splits-v2",
        "candidate": (
            "the free nights in ascending order are cut into consecutive "
            "blocks with numpy.array_split, one block per validation night; "
            "for each candidate in turn and each block in turn, "
            "rng.choice(block, size=2, replace=False) gives the validation "
            "night and then the test night; the rest are train"
        ),
    },
}
SPLITS = ("train", "validation", "test")
TARGET_FRACTIONS = (0.8, 0.1, 0.1)
N_VALIDATION_NIGHTS = 77
N_TEST_NIGHTS = 77
N_CANDIDATES = 10_000
DEFAULT_SEED = 42

# Nights of the two lunar eclipses in the dataset. Both are used for training
# so that the broadband model sees both events; its performance during an
# eclipse therefore cannot be measured on held-out data.
TRAIN_ONLY_NIGHTS = (20211118, 20220515)

ELIGIBILITY = [
    "eligible_infovae", "eligible_dark_ldm", "eligible_moon_ldm",
    "eligible_twilight_ldm", "eligible_moon_mlp", "eligible_ks91",
]
REGIMES = ("dark", "moon", "twilight", "unassigned")

# Observing conditions summarised in balance.csv, by regime.
SHARED_CONDITIONS = ["OBSALT", "TRANSPARENCY_GFA", "SUNALT"]
REGIME_CONDITIONS = {
    "dark": [*SHARED_CONDITIONS, "SOLFLUX"],
    "moon": [*SHARED_CONDITIONS, "MOONSEP", "MOONALT", "MOONFRAC"],
    "twilight": [*SHARED_CONDITIONS, "SUNSEP"],
}
CONDITIONS = sorted({c for cols in REGIME_CONDITIONS.values() for c in cols})
KS91_TRANSPARENCY = 0.9

# Sizes of the Loa paper dataset.
EXPECTED = {"exposures": 20116, "nights": 773}


class SplitError(RuntimeError):
    """The partition cannot be made or failed a check."""


def read_table(path, **kwargs):
    """Read a CSV, converting each number to the nearest float.

    pandas 3 always does this. The default parser of earlier versions can be
    off in the last digit; they need ``float_precision="round_trip"``.
    """
    if int(pd.__version__.split(".")[0]) < 3:
        kwargs["float_precision"] = "round_trip"
    return pd.read_csv(path, **kwargs)


# -------------------------
# Populations
# -------------------------

def objective_populations(manifest):
    """The five populations whose partition fractions define the objective."""
    return {
        "master": np.ones(len(manifest), dtype=bool),
        "dark_ldm": manifest["eligible_dark_ldm"].to_numpy(dtype=bool),
        "moon_ldm": manifest["eligible_moon_ldm"].to_numpy(dtype=bool),
        "twilight_ldm": manifest["eligible_twilight_ldm"].to_numpy(dtype=bool),
        "unassigned": (manifest["regime"] == "unassigned").to_numpy(),
    }


def reported_populations(manifest):
    """Master sample, the four regimes and the six model samples."""
    populations = {"master": np.ones(len(manifest), dtype=bool)}
    for regime in REGIMES:
        populations[regime] = (manifest["regime"] == regime).to_numpy()
    for flag in ELIGIBILITY:
        populations[flag.removeprefix("eligible_")] = manifest[flag].to_numpy(dtype=bool)
    return populations


# -------------------------
# Candidate partitions
# -------------------------

def shuffle_candidates(n_nights, n_candidates, n_validation, n_test, rng):
    """Candidates of the ``shuffle`` method.

    Candidate k is the k-th successive ``rng.permutation(n_nights)``: its
    first ``n_validation`` nights are validation and the next ``n_test`` test.

    Returns
    -------
    validation, test : np.ndarray
        Positions of the held-out nights, one row per candidate.
    """
    order = np.stack([rng.permutation(n_nights) for _ in range(n_candidates)])
    return order[:, :n_validation], order[:, n_validation:n_validation + n_test]


def night_blocks(n_nights, n_blocks):
    """Positions of the nights in each of ``n_blocks`` consecutive blocks."""
    return np.array_split(np.arange(n_nights), n_blocks)


def block_candidates(n_nights, n_candidates, n_blocks, rng):
    """Candidates of the ``blocks`` method.

    For each candidate in turn and each block of ``night_blocks`` in turn,
    two different nights are drawn with
    ``rng.choice(block, size=2, replace=False)``: the first is validation,
    the second test.

    Returns
    -------
    validation, test : np.ndarray, shape (n_candidates, n_blocks)
        Positions of the held-out nights; column b lies in block b.
    """
    blocks = night_blocks(n_nights, n_blocks)
    drawn = np.array([
        [rng.choice(block, size=2, replace=False) for block in blocks]
        for _ in range(n_candidates)
    ])
    return drawn[:, :, 0], drawn[:, :, 1]


def partition_fractions(validation, test, night_counts, total):
    """Exposure fractions of every candidate.

    Parameters
    ----------
    validation, test : np.ndarray, shape (n_candidates, n_held_out_nights)
        Positions of the validation and test nights among the free nights.
    night_counts : np.ndarray, shape (n_free_nights, n_populations)
        Exposures of each population on each free night.
    total : np.ndarray, shape (n_populations,)
        Exposures of each population on all nights, train-only ones included.

    Returns
    -------
    np.ndarray, shape (n_candidates, n_populations, 3)
        Fractions in train, validation and test.
    """
    in_validation = night_counts[validation].sum(axis=1)
    in_test = night_counts[test].sum(axis=1)
    in_train = total - in_validation - in_test
    return np.stack([in_train, in_validation, in_test], axis=2) / total[None, :, None]


def objective(fractions, targets=TARGET_FRACTIONS):
    """J for each candidate: summed squared distance from the target fractions."""
    return ((fractions - np.asarray(targets)) ** 2).sum(axis=(1, 2))


def choose_partition(manifest, method="shuffle", seed=DEFAULT_SEED,
                     n_candidates=N_CANDIDATES, n_validation=N_VALIDATION_NIGHTS,
                     n_test=N_TEST_NIGHTS, train_only=TRAIN_ONLY_NIGHTS):
    """Draw the candidates and return the one with the smallest objective.

    ``method`` is ``"shuffle"`` or ``"blocks"``; see the module docstring.
    With ``"blocks"`` there is one block per validation night, so
    ``n_validation`` and ``n_test`` must be equal.

    Returns
    -------
    night_splits : pd.DataFrame
        Columns NIGHT and split, one row per night in ascending order.
    selection : dict
        Winning candidate index (zero-based), its objective and fractions,
        and the distribution of the objective over all candidates.
    """
    nights = np.sort(manifest["NIGHT"].unique())
    absent = sorted(set(train_only) - set(nights.tolist()))
    if absent:
        raise SplitError(f"train-only nights not in the manifest: {absent}")
    free = nights[~np.isin(nights, train_only)]
    if len(free) <= n_validation + n_test:
        raise SplitError(
            f"{len(free)} nights cannot provide {n_validation} validation and "
            f"{n_test} test nights and leave any for training"
        )

    populations = objective_populations(manifest)
    empty = [name for name, mask in populations.items() if not mask.any()]
    if empty:
        raise SplitError(f"populations without exposures: {empty}")
    night_index = np.searchsorted(nights, manifest["NIGHT"].to_numpy())
    counts = np.stack(
        [np.bincount(night_index[mask], minlength=len(nights))
         for mask in populations.values()], axis=1,
    )
    total = counts.sum(axis=0)
    free_counts = counts[np.isin(nights, free)]

    rng = np.random.default_rng(seed)
    if method == "shuffle":
        validation, test = shuffle_candidates(
            len(free), n_candidates, n_validation, n_test, rng)
    elif method == "blocks":
        if n_validation != n_test:
            raise SplitError(
                "the blocks method takes one validation and one test night "
                f"from each block; got {n_validation} and {n_test} nights"
            )
        validation, test = block_candidates(len(free), n_candidates, n_validation, rng)
    else:
        raise SplitError(f"unknown method {method!r}; choose from {list(METHODS)}")
    fractions = partition_fractions(validation, test, free_counts, total)
    values = objective(fractions)
    winner = int(np.argmin(values))   # the first, if several are equal

    split = pd.Series("train", index=nights)
    split.loc[free[validation[winner]]] = "validation"
    split.loc[free[test[winner]]] = "test"
    night_splits = pd.DataFrame({"NIGHT": nights, "split": split.to_numpy()})

    selection = {
        "method": method,
        "seed": int(seed),
        "candidates": int(n_candidates),
        "winning_candidate": winner,
        "objective": float(values[winner]),
        # Root mean square of f(p, s) - t_s over populations and splits.
        "rms_deviation_percentage_points": float(
            100 * np.sqrt(values[winner] / fractions[winner].size)),
        "candidates_with_the_same_objective": int((values == values[winner]).sum()),
        "objective_over_all_candidates": {
            "minimum": float(values.min()),
            "median": float(np.median(values)),
            "maximum": float(values.max()),
        },
        "fractions": {
            name: dict(zip(SPLITS, fractions[winner, i].tolist()))
            for i, name in enumerate(populations)
        },
    }
    return night_splits, selection


def assign_exposures(manifest, night_splits):
    """``manifest`` with the split of each exposure's night appended."""
    lookup = night_splits.set_index("NIGHT")["split"]
    return manifest.assign(split=lookup.reindex(manifest["NIGHT"]).to_numpy())


# -------------------------
# Counts and diagnostics
# -------------------------

def count_by_split(split_manifest):
    """Exposures, nights and exposure fractions of each population and split."""
    counts = {}
    for name, mask in reported_populations(split_manifest).items():
        rows = split_manifest[mask]
        counts[name] = {
            split: {
                "exposures": int((rows["split"] == split).sum()),
                "nights": int(rows.loc[rows["split"] == split, "NIGHT"].nunique()),
                "fraction": float((rows["split"] == split).mean()),
            }
            for split in SPLITS
        }
        counts[name]["all"] = {
            "exposures": int(len(rows)), "nights": int(rows["NIGHT"].nunique()),
        }
    return counts


def balance_table(split_manifest, conditions):
    """Partition diagnostics with train, validation and test side by side.

    ``conditions`` holds the observing conditions of each exposure, in the
    row order of ``split_manifest``. One row per diagnostic, population,
    variable and statistic.
    """
    def side_by_side(diagnostic, population, variable, statistic, values):
        records.append({
            "diagnostic": diagnostic, "population": population,
            "variable": variable, "statistic": statistic,
            **dict(zip(SPLITS, values)),
        })

    def tally(diagnostic, population, variable, rows):
        by_split = [rows[rows["split"] == split] for split in SPLITS]
        side_by_side(diagnostic, population, variable, "exposures",
                     [len(part) for part in by_split])
        side_by_side(diagnostic, population, variable, "nights",
                     [part["NIGHT"].nunique() for part in by_split])
        return by_split

    records = []
    populations = reported_populations(split_manifest)

    for name, mask in populations.items():
        rows = split_manifest[mask]
        by_split = tally("counts", name, "", rows)
        side_by_side("counts", name, "", "exposure_fraction",
                     [len(part) / len(rows) for part in by_split])

    night = split_manifest["NIGHT"]
    calendar = {
        "year": (night // 10000).astype(str),
        "month_of_year": ((night // 100) % 100).map("{:02d}".format),
        "year_month": (night // 100).astype(str).str.replace(
            r"(\d{4})(\d{2})", r"\1-\2", regex=True),
    }
    for name in ("master", "dark", "moon", "twilight"):
        for unit, labels in calendar.items():
            for label in sorted(labels.unique()):
                rows = split_manifest[populations[name] & (labels == label).to_numpy()]
                tally("calendar", name, f"{unit} {label}", rows)

    statistics = {
        "n": lambda v: v.notna().sum(), "min": lambda v: v.min(),
        "p10": lambda v: v.quantile(0.1), "p50": lambda v: v.quantile(0.5),
        "p90": lambda v: v.quantile(0.9), "max": lambda v: v.max(),
    }
    for regime, columns in REGIME_CONDITIONS.items():
        in_regime = populations[regime]
        for column in columns:
            values = [
                conditions.loc[in_regime & (split_manifest["split"] == split).to_numpy(), column]
                for split in SPLITS
            ]
            for statistic, function in statistics.items():
                side_by_side("conditions", regime, column, statistic,
                             [function(v) for v in values])

    transparency = conditions["TRANSPARENCY_GFA"].to_numpy()
    for label, in_bin in [
        (f"TRANSPARENCY_GFA >= {KS91_TRANSPARENCY}", transparency >= KS91_TRANSPARENCY),
        (f"TRANSPARENCY_GFA < {KS91_TRANSPARENCY}", transparency < KS91_TRANSPARENCY),
    ]:
        tally("ks91_transparency", "ks91", label,
              split_manifest[populations["ks91"] & in_bin])

    return pd.DataFrame.from_records(records)


# -------------------------
# Integrity
# -------------------------

def verify_partition(out_dir, manifest, selection_arguments):
    """Read the written files back and check the partition.

    Returns one record per check, all passed; raises ``SplitError`` at the
    first that does not.
    """
    def require(condition, name):
        if not condition:
            raise SplitError(f"check failed: {name}. {out_dir} is incomplete")
        passed.append({"check": name, "passed": True})

    passed = []
    nights = read_table(out_dir / "night_splits.csv")
    listed = read_table(out_dir / "split_manifest.csv")
    split = listed["split"]
    in_split = {name: listed[split == name] for name in SPLITS}
    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]

    require(
        listed["EXPID"].is_unique
        and np.array_equal(listed["EXPID"], manifest["EXPID"]),
        "every master EXPID appears exactly once, in flux_row order",
    )
    try:
        pd.testing.assert_frame_equal(
            listed.drop(columns="split"), manifest, check_exact=True)
    except AssertionError as error:
        raise SplitError(f"check failed: manifest columns changed\n{error}") from None
    passed.append({
        "check": "every original manifest column is unchanged, including "
                 "source_row, flux_row and the eligibility flags",
        "passed": True,
    })
    require(
        list(listed.columns) == [*manifest.columns, "split"]
        and split.isin(SPLITS).all(),
        "split is the only added column and holds train, validation or test",
    )
    require(
        nights["NIGHT"].is_unique and nights["split"].isin(SPLITS).all()
        and set(nights["NIGHT"]) == set(manifest["NIGHT"]),
        "every observing night has exactly one assignment",
    )
    require(
        (listed.groupby("NIGHT")["split"].nunique() == 1).all()
        and np.array_equal(
            nights.set_index("NIGHT")["split"].reindex(listed["NIGHT"]).to_numpy(),
            split.to_numpy(),
        ),
        "every exposure has the assignment of its night",
    )
    for a, b in pairs:
        require(
            not set(in_split[a]["NIGHT"]) & set(in_split[b]["NIGHT"]),
            f"no NIGHT shared between {a} and {b}",
        )
        require(
            not set(in_split[a]["EXPID"]) & set(in_split[b]["EXPID"]),
            f"no EXPID shared between {a} and {b}",
        )
    require(
        (nights["split"] == "validation").sum() == selection_arguments["n_validation"]
        and (nights["split"] == "test").sum() == selection_arguments["n_test"],
        "validation and test have the specified numbers of nights",
    )
    reserved = nights[nights["NIGHT"].isin(selection_arguments["train_only"])]
    require(
        len(reserved) == len(selection_arguments["train_only"])
        and (reserved["split"] == "train").all(),
        "the eclipse nights are assigned to train",
    )
    require(
        (listed.loc[listed["eclipse_overlap"], "split"] == "train").all(),
        "every exposure overlapping an eclipse is in train",
    )

    # Model samples: the eligibility flag within each global partition.
    night_role = nights.set_index("NIGHT")["split"]
    samples = {}
    for flag in ELIGIBILITY:
        eligible = manifest[manifest[flag].to_numpy(dtype=bool)]
        role = night_role.reindex(eligible["NIGHT"]).to_numpy()
        samples[flag] = {name: eligible[role == name] for name in SPLITS}
        require(
            all(
                set(samples[flag][name]["EXPID"])
                == set(in_split[name].loc[in_split[name][flag], "EXPID"])
                for name in SPLITS
            ),
            f"{flag}: each partition is the flag within the global partition",
        )
        require(
            sum(len(samples[flag][name]) for name in SPLITS) == len(eligible)
            and all(len(samples[flag][name]) > 0 for name in SPLITS),
            f"{flag}: every eligible exposure is in exactly one non-empty partition",
        )
    infovae = samples["eligible_infovae"]
    for flag in ELIGIBILITY[1:]:
        model = samples[flag]
        seen_expid = set(infovae["train"]["EXPID"]) | set(infovae["validation"]["EXPID"])
        seen_night = set(infovae["train"]["NIGHT"]) | set(infovae["validation"]["NIGHT"])
        require(
            not set(model["validation"]["EXPID"]) & set(infovae["train"]["EXPID"])
            and not set(model["validation"]["NIGHT"]) & set(infovae["train"]["NIGHT"]),
            f"{flag}: no validation exposure or night is in InfoVAE train",
        )
        require(
            not set(model["test"]["EXPID"]) & seen_expid
            and not set(model["test"]["NIGHT"]) & seen_night,
            f"{flag}: no test exposure or night is in InfoVAE train or validation",
        )

    if selection_arguments["method"] == "blocks":
        free = nights[~nights["NIGHT"].isin(selection_arguments["train_only"])]
        role = free.sort_values("NIGHT")["split"].to_numpy()
        blocks = night_blocks(len(role), selection_arguments["n_validation"])
        require(
            all((role[block] == "validation").sum() == 1
                and (role[block] == "test").sum() == 1 for block in blocks),
            "every block of consecutive nights has exactly one validation "
            "and one test night",
        )

    again, _ = choose_partition(manifest, **selection_arguments)
    require(
        again["NIGHT"].tolist() == nights["NIGHT"].tolist()
        and again["split"].tolist() == nights["split"].tolist(),
        "repeating the selection with the same seed gives the same assignment",
    )
    return passed


# -------------------------
# Provenance
# -------------------------

def describe_file(path):
    path = Path(path)
    return {"path": str(path.resolve()), "sha256": sha256sum(path),
            "bytes": path.stat().st_size}


def git_state(script):
    """Revision of the checkout holding ``script``, and whether it is committed."""
    def git(*args):
        try:
            done = subprocess.run(["git", *args], cwd=script.parent,
                                  capture_output=True, text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return None
        return done.stdout.strip()

    top = git("rev-parse", "--show-toplevel")
    try:
        relative = script.relative_to(Path(top).resolve()).as_posix()
    except (TypeError, ValueError):
        return {"revision": None, "script": script.name,
                "script_sha256": sha256sum(script)}
    return {
        "revision": git("rev-parse", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "script": relative,
        "script_sha256": sha256sum(script),
        "script_matches_revision": (
            git("rev-parse", f"HEAD:{relative}") == git("hash-object", str(script))
        ),
    }


# -------------------------
# Command line
# -------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Assign the nights of the Loa paper dataset to train, "
                    "validation and test",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset-dir", type=Path, required=True,
                        help="Dataset written by prepare_loa_paper.py")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Directory to create. Must not already hold a "
                             "partition")
    parser.add_argument("--method", choices=list(METHODS), default="shuffle",
                        help="How candidate partitions are drawn: 'blocks' "
                             "takes one validation and one test night from "
                             "every block of consecutive nights (partition "
                             "v2); 'shuffle' takes them from anywhere in the "
                             "survey (partition v1)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Seed of numpy.random.default_rng")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    command = shlex.join(
        ["python", *(sys.argv if argv is None else [__file__, *map(str, argv)])]
    )
    out_dir = args.output_dir
    outputs = ["night_splits.csv", "split_manifest.csv", "balance.csv"]
    existing = [n for n in [*outputs, "split_summary.json"] if (out_dir / n).exists()]
    if existing:
        raise SplitError(f"{out_dir} already holds {existing}; choose a new directory")

    # The dataset is used only if it is the one its own summary describes.
    files = {name: args.dataset_dir / name for name in
             ["sample_manifest.csv", "metadata_clean.csv", "preparation_summary.json"]}
    inputs = {name: describe_file(path) for name, path in files.items()}
    prepared = json.loads(files["preparation_summary.json"].read_text())
    for name in ["sample_manifest.csv", "metadata_clean.csv"]:
        if inputs[name]["sha256"] != prepared["outputs"][name]["sha256"]:
            raise SplitError(f"{files[name]} differs from the file its dataset summary records")

    manifest = read_table(files["sample_manifest.csv"])
    sizes = {"exposures": int(manifest["EXPID"].nunique()),
             "nights": int(manifest["NIGHT"].nunique())}
    if len(manifest) != sizes["exposures"] or sizes != EXPECTED:
        raise SplitError(f"the manifest has {len(manifest)} rows, {sizes}; expected {EXPECTED}")
    print(f"Partitioning {sizes['exposures']:,} exposures on {sizes['nights']} nights "
          f"(method {args.method}, seed {args.seed}, {N_CANDIDATES:,} candidates)")

    arguments = {"method": args.method, "seed": args.seed, "n_candidates": N_CANDIDATES,
                 "n_validation": N_VALIDATION_NIGHTS, "n_test": N_TEST_NIGHTS,
                 "train_only": TRAIN_ONLY_NIGHTS}
    night_splits, selection = choose_partition(manifest, **arguments)
    split_manifest = assign_exposures(manifest, night_splits)
    print(f"  candidate {selection['winning_candidate']} has the smallest "
          f"objective, J = {selection['objective']:.3e}")

    # Observing conditions are read only now, for the diagnostics.
    conditions = read_table(files["metadata_clean.csv"],
                            usecols=["EXPID", "NIGHT", *CONDITIONS])
    if not (np.array_equal(conditions["EXPID"], manifest["EXPID"])
            and np.array_equal(conditions["NIGHT"], manifest["NIGHT"])):
        raise SplitError("metadata_clean.csv and the manifest disagree on EXPID or NIGHT")
    balance = balance_table(split_manifest, conditions)

    out_dir.mkdir(parents=True, exist_ok=True)
    night_splits.to_csv(out_dir / "night_splits.csv", index=False)
    split_manifest.to_csv(out_dir / "split_manifest.csv", index=False)
    balance.to_csv(out_dir / "balance.csv", index=False, float_format="%.6g")

    checks = verify_partition(out_dir, manifest, arguments)
    print(f"  {len(checks)} integrity checks passed")

    counts = count_by_split(split_manifest)
    summary = {
        "split_version": METHODS[args.method]["version"],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": command,
        "working_directory": str(Path.cwd()),
        "git": git_state(Path(__file__).resolve()),
        "packages": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__},
        "inputs": {"dataset_version": prepared.get("dataset_version"), **inputs},
        "outputs": {
            name: {k: v for k, v in describe_file(out_dir / name).items() if k != "path"}
            for name in outputs
        },
        "method": {
            "name": args.method,
            "unit": "observing night; every exposure takes the split of its night",
            "generator": "numpy.random.default_rng(seed), created once",
            "candidate": METHODS[args.method]["candidate"],
            "night_counts": {
                "train": int((night_splits["split"] == "train").sum()),
                "validation": N_VALIDATION_NIGHTS, "test": N_TEST_NIGHTS,
            },
            "objective": "J = sum over populations p and splits s of (f(p, s) - t_s)^2",
            "objective_populations": list(objective_populations(manifest)),
            "target_fractions": dict(zip(SPLITS, TARGET_FRACTIONS)),
            "tie_rule": "earliest candidate",
            "selection_inputs": "exposure counts per night only",
        },
        "selection": selection,
        "eclipse": {
            "train_only_nights": list(TRAIN_ONLY_NIGHTS),
            "eclipse_overlap_exposures": {
                split: int((split_manifest["eclipse_overlap"]
                            & (split_manifest["split"] == split)).sum())
                for split in SPLITS
            },
            "note": (
                "Both lunar eclipses in the dataset are in train, so "
                "performance during an eclipse cannot be evaluated on "
                "held-out data."
            ),
        },
        "counts": counts,
        "integrity": checks,
    }
    with open(out_dir / "split_summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    for name in ("master", "dark_ldm", "moon_ldm", "twilight_ldm", "moon_mlp", "ks91"):
        row = counts[name]
        print(f"  {name:12s} " + "  ".join(
            f"{split} {row[split]['exposures']:>6,} ({row[split]['fraction']:.3f})"
            for split in SPLITS))
    print(f"Done: {out_dir}")
    return summary


if __name__ == "__main__":
    try:
        main()
    except (SplitError, FileNotFoundError) as error:
        sys.exit(f"Error: {error}")
