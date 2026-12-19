#!/usr/bin/env python
"""Prepare the corrected Loa dataset used for the final paper analysis.

Reads the Loa sky-spectrum stack (a metadata CSV and a flux array paired row
for row), regenerates every derived metadata column with the current desisky
functions, applies the sample selection of the paper and writes a
self-contained dataset directory.

Usage:
    python scripts/prepare_loa_paper.py \
        --meta-path raw_data/full_sky_spec_loa.csv \
        --flux-path raw_data/full_sky_spec_loa.npy \
        --output-dir training_data/loa_paper_v1

Outputs:
    metadata_clean.csv        master sample, one row per exposure
    flux_clean.npy            spectra of the master sample, in the same order
    flux_clean.npz            the same array under the key "flux"
    metadata_moon.csv         Moon rows of metadata_clean.csv (broadband MLP)
    sample_manifest.csv       regime and model eligibility of every exposure
    preparation_summary.json  inputs, hashes, command, criteria and counts

Selection (see ``SELECTION`` below for the text stored with the dataset):
    master    finite TRANSPARENCY_GFA > 0, and not a Dark exposure without
              SOLFLUX. Nothing is removed by date.
    Dark      SUNALT < -20, MOONALT < -5
    Moon      SUNALT < -20, MOONALT > 5, MOONFRAC > 0.5, MOONSEP <= 90
    Twilight  SUNALT > -20, MOONALT <= -5, SUNSEP <= 110

Spectra are copied unchanged (values, units, dtype and the 7,781-pixel grid)
and keep their order in the source stack. ``source_row`` in the manifest is
the zero-based row in the source files and ``flux_row`` the zero-based row in
``flux_clean``. No training, validation or test labels are assigned here.

The counts agreed for the Loa sample are listed in ``EXPECTED``. The script
stops before writing anything if the input does not reproduce them, and never
writes into a directory that already holds one of the output files.
``preparation_summary.json`` is written last, after the files on disk have
been read back and compared with the source, so a directory without it is
incomplete.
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

from desisky.data import (
    add_ecliptic_coordinates,
    add_galactic_coordinates,
    attach_solar_flux,
    compute_eclipse_fraction,
    compute_eclipse_overlap,
    default_root,
    load_eclipse_catalog,
    load_solar_flux,
    sha256sum,
)
from desisky.data._enrich import ECLIPSE_CATALOG_FILENAME, ECLIPSE_CATALOG_SUBDIR
# The columns each model is trained on, taken from the training scripts so
# that eligibility is decided on exactly those inputs.
from desisky.scripts.train_broadband import INPUT_FEATURES as MLP_FEATURES
from desisky.scripts.train_ldm import CONDITIONING_COLS

DATASET_VERSION = "loa-paper-v1"
N_WAVELENGTH = 7781
SOLAR_TOLERANCE = "12h"

MAG_ALIASES = {
    "V": "SKY_MAG_V_SPEC",
    "g": "SKY_MAG_G_SPEC",
    "r": "SKY_MAG_R_SPEC",
    "z": "SKY_MAG_Z_SPEC",
}
BANDS = list(MAG_ALIASES)

# Columns this script regenerates. Any of them present in the input is
# dropped first, so that no value from an earlier calculation survives.
DERIVED_COLUMNS = [
    "ECLIPSE_FRAC", "SOLFLUX", "GALLON", "GALLAT", "ECLLON", "ECLLAT",
    *BANDS, "ECLIPSE_OVERLAP",
]
REQUIRED_COLUMNS = [
    "EXPID", "NIGHT", "MJD", "EXPTIME", "TILERA", "TILEDEC",
    "TRANSPARENCY_GFA", "SUNALT", "SUNSEP", "MOONALT", "MOONSEP", "MOONFRAC",
    "OBSALT", *MAG_ALIASES.values(),
]

REGIMES = ("dark", "moon", "twilight")
KS91_MIN_DEG, KS91_MAX_DEG = 31.0, 90.0
# Nights that earlier versions of the dataset removed by date. They are kept;
# the range is only used to confirm that.
FORMERLY_EXCLUDED_NIGHTS = (20210604, 20210612)

ELIGIBILITY = [
    "eligible_infovae", "eligible_dark_ldm", "eligible_moon_ldm",
    "eligible_twilight_ldm", "eligible_moon_mlp", "eligible_ks91",
]
MANIFEST_COLUMNS = [
    "EXPID", "NIGHT", "source_row", "flux_row", "regime", "eclipse_overlap",
    "ECLIPSE_FRAC", *ELIGIBILITY,
]
OUTPUT_FILES = [
    "metadata_clean.csv", "flux_clean.npy", "flux_clean.npz",
    "metadata_moon.csv", "sample_manifest.csv", "preparation_summary.json",
]

SELECTION = {
    "master": [
        "TRANSPARENCY_GFA finite and > 0",
        "not (Dark and SOLFLUX missing)",
        "no exclusion by date, eclipse or regime",
    ],
    "regimes": {
        "all": "TRANSPARENCY_GFA > 0",
        "dark": "SUNALT < -20 and MOONALT < -5",
        "moon": "SUNALT < -20 and MOONALT > 5 and MOONFRAC > 0.5 and MOONSEP <= 90",
        "twilight": "SUNALT > -20 and MOONALT <= -5 and SUNSEP <= 110",
        "unassigned": "master exposures in none of the three regimes",
    },
    "eligibility": {
        "eligible_infovae": "every master exposure",
        "eligible_dark_ldm": "Dark with finite conditioning",
        "eligible_moon_ldm": "Moon with finite conditioning and no eclipse overlap",
        "eligible_twilight_ldm": "Twilight with finite conditioning",
        "eligible_moon_mlp": "Moon with finite inputs and finite V, g, r, z",
        "eligible_ks91": (
            "eligible_moon_mlp, no eclipse overlap, "
            f"{KS91_MIN_DEG:g} <= OBSALT <= {KS91_MAX_DEG:g} and "
            f"{KS91_MIN_DEG:g} <= MOONSEP <= {KS91_MAX_DEG:g}"
        ),
    },
    "eclipse_overlap": (
        "compute_eclipse_overlap: [MJD, MJD + EXPTIME] overlaps the interval "
        "between first and last penumbral contact (P1 to P4)"
    ),
    "solar_flux_tolerance": SOLAR_TOLERANCE,
    "ldm_conditioning": CONDITIONING_COLS,
    "mlp_inputs": MLP_FEATURES,
    "mlp_targets": BANDS,
}

# Counts agreed for the Loa sample.
EXPECTED = {
    "source exposures": 20196,
    "excluded: TRANSPARENCY_GFA not finite": 0,
    "excluded: TRANSPARENCY_GFA <= 0": 78,
    "excluded: Dark without SOLFLUX (EXPID)": [87812, 87813],
    "retained without SOLFLUX (not Dark)": 4,
    "formerly excluded nights retained": 181,
    "master exposures": 20116,
    "master nights": 773,
    "dark": 8623,
    "moon": 5434,
    "twilight": 936,
    "unassigned": 5123,
    "eligible_infovae": 20116,
    "eligible_dark_ldm": 8623,
    "eligible_moon_ldm": 5411,
    "eligible_twilight_ldm": 936,
    "eligible_moon_mlp": 5434,
    "eligible_ks91": 5371,
    "eclipse overlaps": 27,
    "eclipse overlaps in Moon": 23,
}


class PreparationError(RuntimeError):
    """The dataset cannot be prepared as specified."""


def read_table(path):
    """Read a CSV, converting each number to the nearest float.

    pandas 3 always does this. The default parser of earlier versions can be
    off in the last digit, which would make the metadata written here depend
    on the pandas version; they need ``float_precision="round_trip"``.
    """
    if int(pd.__version__.split(".")[0]) >= 3:
        return pd.read_csv(path)
    return pd.read_csv(path, float_precision="round_trip")


# -------------------------
# Derived columns
# -------------------------

def _finite(metadata, columns):
    """Rows whose ``columns`` are all finite as float32, the training dtype."""
    return np.isfinite(metadata[columns].to_numpy(dtype=np.float32)).all(axis=1)


def enrich(metadata, solar_flux_df, eclipse_df):
    """Return ``metadata`` with every derived column regenerated.

    Rows keep their order. Derived columns already present are discarded and
    recomputed. Raises ``PreparationError`` if an input is missing or a
    derived column cannot be produced for every row; SOLFLUX alone may be
    missing for individual exposures with no measurement within the tolerance.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in metadata.columns]
    if missing:
        raise PreparationError(f"metadata lacks required columns: {missing}")

    meta = metadata.drop(columns=[c for c in DERIVED_COLUMNS if c in metadata.columns])
    source_columns = list(meta.columns)

    mjd = pd.to_numeric(meta["MJD"], errors="coerce").to_numpy(dtype=float)
    exptime = pd.to_numeric(meta["EXPTIME"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(mjd).all():
        raise PreparationError("MJD is not finite for every exposure")
    if not (np.isfinite(exptime) & (exptime > 0)).all():
        raise PreparationError("EXPTIME is not finite and positive for every exposure")

    timing = {"eclipse_df": eclipse_df, "mjd_col": "MJD", "exptime_col": "EXPTIME"}
    meta["ECLIPSE_FRAC"] = compute_eclipse_fraction(meta, **timing)
    meta["ECLIPSE_OVERLAP"] = compute_eclipse_overlap(meta, **timing)
    meta = attach_solar_flux(
        meta, solar_flux_df, time_tolerance=SOLAR_TOLERANCE, verbose=False,
    )
    meta = add_galactic_coordinates(meta)
    meta = add_ecliptic_coordinates(meta)
    for alias, column in MAG_ALIASES.items():
        meta[alias] = meta[column]

    absent = [c for c in DERIVED_COLUMNS if c not in meta.columns]
    if absent:
        raise PreparationError(f"enrichment did not produce: {absent}")
    if len(meta) != len(metadata) or not np.array_equal(
        meta["EXPID"].to_numpy(), metadata["EXPID"].to_numpy()
    ):
        raise PreparationError("enrichment changed the number or order of rows")

    fraction = meta["ECLIPSE_FRAC"].to_numpy(dtype=float)
    overlap = meta["ECLIPSE_OVERLAP"].to_numpy()
    if overlap.dtype != bool:
        raise PreparationError("ECLIPSE_OVERLAP is not boolean")
    if not (np.isfinite(fraction) & (fraction >= 0) & (fraction <= 1)).all():
        raise PreparationError("ECLIPSE_FRAC is not within [0, 1] for every exposure")
    if (fraction[~overlap] > 0).any():
        raise PreparationError("ECLIPSE_FRAC > 0 for an exposure outside every eclipse")
    if not _finite(meta, ["GALLON", "GALLAT", "ECLLON", "ECLLAT"]).all():
        raise PreparationError("sky coordinates are not finite for every exposure")
    if not np.isfinite(meta["SOLFLUX"].to_numpy(dtype=float)).any():
        raise PreparationError("no exposure was matched to a solar flux measurement")

    return meta[source_columns + DERIVED_COLUMNS]


# -------------------------
# Selection
# -------------------------

def regime_masks(metadata):
    """Boolean arrays for the Dark, Moon and Twilight regimes."""
    m = metadata
    usable = m["TRANSPARENCY_GFA"] > 0
    masks = {
        "dark": usable & (m["SUNALT"] < -20) & (m["MOONALT"] < -5),
        "moon": (
            usable & (m["SUNALT"] < -20) & (m["MOONALT"] > 5)
            & (m["MOONFRAC"] > 0.5) & (m["MOONSEP"] <= 90)
        ),
        "twilight": (
            usable & (m["SUNALT"] > -20) & (m["MOONALT"] <= -5)
            & (m["SUNSEP"] <= 110)
        ),
    }
    masks = {name: mask.to_numpy(dtype=bool) for name, mask in masks.items()}
    if (sum(mask.astype(int) for mask in masks.values()) > 1).any():
        raise PreparationError("an exposure satisfies more than one regime definition")
    return masks


def select_master(metadata):
    """Master-sample mask for enriched ``metadata`` and the counts behind it."""
    transparency = pd.to_numeric(
        metadata["TRANSPARENCY_GFA"], errors="coerce"
    ).to_numpy(dtype=float)
    finite = np.isfinite(transparency)
    usable = finite & (transparency > 0)
    no_solflux = ~np.isfinite(metadata["SOLFLUX"].to_numpy(dtype=float))
    dark_without_solflux = regime_masks(metadata)["dark"] & no_solflux
    master = usable & ~dark_without_solflux

    night = metadata["NIGHT"].to_numpy()
    formerly_excluded = (
        (night >= FORMERLY_EXCLUDED_NIGHTS[0]) & (night <= FORMERLY_EXCLUDED_NIGHTS[1])
    )
    expid = metadata["EXPID"].to_numpy()
    cutflow = {
        "source exposures": len(metadata),
        "excluded: TRANSPARENCY_GFA not finite": int((~finite).sum()),
        "excluded: TRANSPARENCY_GFA <= 0": int((finite & ~usable).sum()),
        "excluded: Dark without SOLFLUX (EXPID)": sorted(
            int(e) for e in expid[dark_without_solflux]
        ),
        "retained without SOLFLUX (not Dark)": int((master & no_solflux).sum()),
        "retained without SOLFLUX (EXPID)": sorted(
            int(e) for e in expid[master & no_solflux]
        ),
        "formerly excluded nights in source": int(formerly_excluded.sum()),
        "formerly excluded nights retained": int((master & formerly_excluded).sum()),
        "master exposures": int(master.sum()),
        "master nights": int(pd.unique(night[master]).size),
    }
    return master, cutflow


def build_manifest(metadata, source_row):
    """Regime and model eligibility of each row of master ``metadata``."""
    masks = regime_masks(metadata)
    overlap = metadata["ECLIPSE_OVERLAP"].to_numpy(dtype=bool)
    in_ks91_range = (
        metadata["OBSALT"].between(KS91_MIN_DEG, KS91_MAX_DEG)
        & metadata["MOONSEP"].between(KS91_MIN_DEG, KS91_MAX_DEG)
    ).to_numpy(dtype=bool)
    ldm = {r: masks[r] & _finite(metadata, CONDITIONING_COLS[r]) for r in REGIMES}
    mlp = masks["moon"] & _finite(metadata, MLP_FEATURES + BANDS)

    manifest = pd.DataFrame({
        "EXPID": metadata["EXPID"].to_numpy(),
        "NIGHT": metadata["NIGHT"].to_numpy(),
        "source_row": np.asarray(source_row, dtype=np.int64),
        "flux_row": np.arange(len(metadata), dtype=np.int64),
        "regime": np.select(
            [masks[r] for r in REGIMES], list(REGIMES), default="unassigned"
        ),
        "eclipse_overlap": overlap,
        "ECLIPSE_FRAC": metadata["ECLIPSE_FRAC"].to_numpy(dtype=float),
        "eligible_infovae": np.ones(len(metadata), dtype=bool),
        "eligible_dark_ldm": ldm["dark"],
        "eligible_moon_ldm": ldm["moon"] & ~overlap,
        "eligible_twilight_ldm": ldm["twilight"],
        "eligible_moon_mlp": mlp,
        "eligible_ks91": mlp & ~overlap & in_ks91_range,
    })
    return manifest[MANIFEST_COLUMNS]


def prepare(metadata, flux, solar_flux_df, eclipse_df):
    """Enrich, select and label the dataset.

    Parameters
    ----------
    metadata : pd.DataFrame
        Source metadata, one row per exposure.
    flux : np.ndarray
        Source spectra, shape (len(metadata), 7781). May be memory-mapped.
    solar_flux_df, eclipse_df : pd.DataFrame
        Solar flux table and eclipse catalogue, as returned by
        ``load_solar_flux`` and ``load_eclipse_catalog``.

    Returns
    -------
    metadata_clean, flux_clean, manifest, cutflow
        The master sample with one mask applied to metadata and spectra
        alike, its manifest and the selection counts.
    """
    if flux.ndim != 2 or flux.shape[1] != N_WAVELENGTH:
        raise PreparationError(
            f"flux has shape {flux.shape}; expected (N, {N_WAVELENGTH})"
        )
    if len(metadata) != flux.shape[0]:
        raise PreparationError(
            f"metadata has {len(metadata)} rows but flux has {flux.shape[0]}"
        )
    if not metadata["EXPID"].is_unique:
        raise PreparationError("EXPID is not unique in the source metadata")

    enriched = enrich(metadata.reset_index(drop=True), solar_flux_df, eclipse_df)
    master, cutflow = select_master(enriched)
    source_row = np.flatnonzero(master)

    metadata_clean = enriched[master].reset_index(drop=True)
    flux_clean = np.ascontiguousarray(flux[source_row])
    if flux_clean.dtype != flux.dtype:
        raise PreparationError("the flux dtype changed during selection")
    if not np.isfinite(flux_clean).all():
        raise PreparationError("the master sample contains non-finite flux values")

    manifest = build_manifest(metadata_clean, source_row)
    return metadata_clean, flux_clean, manifest, cutflow


# -------------------------
# Counts and checks
# -------------------------

def count_exposures(manifest):
    """Exposures and unique nights by regime and by eligibility flag."""
    def tally(mask):
        return {
            "exposures": int(mask.sum()),
            "nights": int(manifest.loc[mask, "NIGHT"].nunique()),
        }

    overlap = manifest["eclipse_overlap"]
    return {
        "master": tally(np.ones(len(manifest), dtype=bool)),
        "regime": {
            name: tally(manifest["regime"] == name)
            for name in (*REGIMES, "unassigned")
        },
        "eligibility": {flag: tally(manifest[flag]) for flag in ELIGIBILITY},
        "eclipse": {
            "eclipse overlaps": int(overlap.sum()),
            "eclipse overlaps in Moon": int(
                (overlap & (manifest["regime"] == "moon")).sum()
            ),
            "ECLIPSE_FRAC > 0": int((manifest["ECLIPSE_FRAC"] > 0).sum()),
        },
    }


def compare_with_expected(cutflow, counts, expected):
    """One record per expected quantity: name, expected, actual and passed."""
    actual = dict(cutflow)
    actual.update({name: c["exposures"] for name, c in counts["regime"].items()})
    actual.update({name: c["exposures"] for name, c in counts["eligibility"].items()})
    actual.update(counts["eclipse"])
    return [
        {
            "check": name,
            "expected": value,
            "actual": actual[name],
            "passed": actual[name] == value,
        }
        for name, value in expected.items()
    ]


def _identical(array, reference, rows=None, step=2048):
    """True if ``array`` equals ``reference[rows]`` byte for byte."""
    if rows is None:
        rows = np.arange(len(reference))
    return (
        array.dtype == reference.dtype
        and array.shape == (len(rows), *reference.shape[1:])
        and all(
            array[i:i + step].tobytes() == reference[rows[i:i + step]].tobytes()
            for i in range(0, len(rows), step)
        )
    )


def verify_outputs(out_dir, source_metadata, source_flux, manifest):
    """Read the written files back and compare them with the source.

    Returns the names of the checks, all of which passed; raises
    ``PreparationError`` at the first one that does not.
    """
    def require(condition, name):
        if not condition:
            raise PreparationError(
                f"verification failed: {name}. {out_dir} is incomplete"
            )
        passed.append(name)

    def require_same_table(table, reference, name):
        try:
            pd.testing.assert_frame_equal(table, reference, check_exact=True)
        except AssertionError as error:
            raise PreparationError(
                f"verification failed: {name}. {out_dir} is incomplete\n{error}"
            ) from None
        passed.append(name)

    passed = []
    meta = read_table(out_dir / "metadata_clean.csv")
    moon = read_table(out_dir / "metadata_moon.csv")
    listed = read_table(out_dir / "sample_manifest.csv")
    flux = np.load(out_dir / "flux_clean.npy", mmap_mode="r")
    rows = listed["source_row"].to_numpy()

    require(meta["EXPID"].is_unique, "EXPID is unique")
    require(
        len(meta) == len(listed) == flux.shape[0],
        "metadata, manifest and flux have the same number of rows",
    )
    require(
        flux.shape[1] == N_WAVELENGTH and flux.dtype == source_flux.dtype,
        "flux keeps the source dtype and wavelength grid",
    )
    require(
        np.array_equal(listed["EXPID"], meta["EXPID"])
        and np.array_equal(listed["flux_row"], np.arange(len(listed))),
        "manifest rows follow the order of metadata and flux",
    )
    require(
        (np.diff(rows) > 0).all()
        and np.array_equal(source_metadata["EXPID"].to_numpy()[rows], meta["EXPID"]),
        "source order is preserved and source_row points at the same EXPID",
    )
    require_same_table(listed, manifest, "the manifest on disk equals the one computed")

    require(
        _identical(flux, source_flux, rows),
        "every spectrum is identical to its source row",
    )
    with np.load(out_dir / "flux_clean.npz") as archive:
        require(
            archive.files == ["flux"] and _identical(archive["flux"], flux),
            "flux_clean.npz holds the same array under the key 'flux'",
        )
    require(np.isfinite(flux).all(), "all spectra are finite")

    kept = [c for c in source_metadata.columns if c not in DERIVED_COLUMNS]
    require_same_table(
        meta[kept], source_metadata.iloc[rows][kept].reset_index(drop=True),
        "source metadata columns are unchanged",
    )

    require(
        np.array_equal(meta["ECLIPSE_OVERLAP"], listed["eclipse_overlap"])
        and np.array_equal(meta["ECLIPSE_FRAC"], listed["ECLIPSE_FRAC"])
        and meta["ECLIPSE_FRAC"].between(0, 1).all(),
        "eclipse columns agree between metadata and manifest, within [0, 1]",
    )
    require(
        all(meta[alias].equals(meta[column]) for alias, column in MAG_ALIASES.items()),
        "V, g, r, z equal the SKY_MAG_*_SPEC columns",
    )
    for flag, columns in [
        ("eligible_dark_ldm", CONDITIONING_COLS["dark"]),
        ("eligible_moon_ldm", CONDITIONING_COLS["moon"]),
        ("eligible_twilight_ldm", CONDITIONING_COLS["twilight"]),
        ("eligible_moon_mlp", MLP_FEATURES + BANDS),
        ("eligible_ks91", MLP_FEATURES + BANDS),
    ]:
        require(
            _finite(meta[listed[flag].to_numpy()], columns).all(),
            f"{flag}: required inputs are finite",
        )
    require_same_table(
        moon, meta[listed["eligible_moon_mlp"].to_numpy()].reset_index(drop=True),
        "metadata_moon.csv equals the eligible_moon_mlp rows of metadata_clean.csv",
    )
    return passed


# -------------------------
# Provenance
# -------------------------

def describe_file(path):
    path = Path(path)
    return {
        "path": str(path.resolve()),
        "sha256": sha256sum(path),
        "bytes": path.stat().st_size,
    }


def git_state(script):
    """Revision of the checkout holding ``script``, and whether it is committed."""
    def git(*args):
        try:
            done = subprocess.run(
                ["git", *args], cwd=script.parent, capture_output=True,
                text=True, check=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return done.stdout.strip()

    top = git("rev-parse", "--show-toplevel")
    try:
        relative = script.relative_to(Path(top).resolve()).as_posix()
    except (TypeError, ValueError):
        top, relative = None, script.name
    committed = git("rev-parse", f"HEAD:{relative}") if top else None
    changed = git(
        "status", "--porcelain", "--untracked-files=no", "--",
        ":(top)src", ":(top)scripts",
    )
    return {
        "revision": git("rev-parse", "HEAD") if top else None,
        "branch": git("rev-parse", "--abbrev-ref", "HEAD") if top else None,
        "script": relative,
        "script_sha256": sha256sum(script),
        "script_matches_revision": (
            committed is not None and committed == git("hash-object", str(script))
        ),
        "uncommitted_changes_in_src_or_scripts": (
            changed.splitlines() if top and changed is not None else None
        ),
    }


def package_versions():
    import astropy
    import desisky

    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "desisky": desisky.__version__,
        "desisky_location": str(Path(desisky.__file__).resolve().parent),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "astropy": astropy.__version__,
    }


# -------------------------
# Command line
# -------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare the corrected Loa dataset for the final paper analysis",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--meta-path", type=Path, required=True,
                        help="Source metadata CSV, one row per exposure")
    parser.add_argument("--flux-path", type=Path, required=True,
                        help="Source flux array (.npy), paired row for row "
                             "with the metadata")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Dataset directory to create. Must not already "
                             "hold any of the output files")
    parser.add_argument("--solar-flux-path", type=Path, default=None,
                        help="Solar flux CSV with columns datetime and "
                             "fluxobsflux. Default: the desisky copy, "
                             "downloaded on first use")
    parser.add_argument("--eclipse-catalog-path", type=Path, default=None,
                        help="NASA Five Millennium Canon lunar eclipse "
                             "catalogue. Default: the desisky copy, "
                             "downloaded on first use")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    command = shlex.join(
        ["python", *(sys.argv if argv is None else [__file__, *map(str, argv)])]
    )
    out_dir = args.output_dir

    existing = [name for name in OUTPUT_FILES if (out_dir / name).exists()]
    if existing:
        raise PreparationError(
            f"{out_dir} already holds {existing}; choose a new directory"
        )

    print(f"Preparing {DATASET_VERSION}")
    metadata = read_table(args.meta_path)
    flux = np.load(args.flux_path, mmap_mode="r")
    print(f"  source: {len(metadata):,} exposures, flux {flux.shape} {flux.dtype}")

    if args.solar_flux_path is None:
        solar_flux_df = load_solar_flux()
        solar_path = default_root() / "auxiliary" / "solarflux-2004-2025.csv"
    else:
        solar_path = args.solar_flux_path
        solar_flux_df = read_table(solar_path)
        solar_flux_df["datetime"] = pd.to_datetime(solar_flux_df["datetime"])
    if args.eclipse_catalog_path is None:
        eclipse_df = load_eclipse_catalog()
        eclipse_path = default_root() / ECLIPSE_CATALOG_SUBDIR / ECLIPSE_CATALOG_FILENAME
    else:
        eclipse_path = args.eclipse_catalog_path
        eclipse_df = load_eclipse_catalog(catalog_path=eclipse_path, download=False)

    metadata_clean, flux_clean, manifest, cutflow = prepare(
        metadata, flux, solar_flux_df, eclipse_df,
    )
    counts = count_exposures(manifest)
    checks = compare_with_expected(cutflow, counts, EXPECTED)
    for check in checks:
        status = "ok  " if check["passed"] else "FAIL"
        print(f"  {status} {check['check']}: {check['actual']}"
              + ("" if check["passed"] else f" (expected {check['expected']})"))
    if not all(check["passed"] for check in checks):
        raise PreparationError(
            "the input does not reproduce the agreed sample; nothing was written"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Writing {out_dir}/")
    metadata_clean.to_csv(out_dir / "metadata_clean.csv", index=False)
    np.save(out_dir / "flux_clean.npy", flux_clean)
    np.savez(out_dir / "flux_clean.npz", flux=flux_clean)
    metadata_clean[manifest["eligible_moon_mlp"].to_numpy()].to_csv(
        out_dir / "metadata_moon.csv", index=False,
    )
    manifest.to_csv(out_dir / "sample_manifest.csv", index=False)

    verified = verify_outputs(out_dir, metadata, flux, manifest)
    print(f"  {len(verified)} checks of the written files passed")

    summary = {
        "dataset_version": DATASET_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": command,
        "working_directory": str(Path.cwd()),
        "git": git_state(Path(__file__).resolve()),
        "packages": package_versions(),
        "inputs": {
            "metadata": describe_file(args.meta_path),
            "flux": describe_file(args.flux_path),
        },
        "auxiliary": {
            "solar_flux": describe_file(solar_path),
            "eclipse_catalog": describe_file(eclipse_path),
        },
        "outputs": {
            name: {k: v for k, v in describe_file(out_dir / name).items() if k != "path"}
            for name in OUTPUT_FILES[:-1]
        },
        "flux": {"shape": list(flux_clean.shape), "dtype": str(flux_clean.dtype)},
        "selection": SELECTION,
        "cutflow": cutflow,
        "counts": counts,
        "expected_counts": checks,
        "verification": verified,
    }
    with open(out_dir / "preparation_summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    print(f"Done: {len(manifest):,} exposures on "
          f"{counts['master']['nights']} nights in {out_dir}")
    return summary


if __name__ == "__main__":
    try:
        main()
    except (PreparationError, FileNotFoundError) as error:
        sys.exit(f"Error: {error}")
