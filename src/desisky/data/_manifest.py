# SPDX-FileCopyrightText: 2025-present MatthewDowicz <mjdowicz@gmail.com>
#
# SPDX-License-Identifier: MIT

"""
A fixed train/validation/test partition shared by all models.

A split manifest lists every exposure of a prepared dataset once, in the row
order of the flux array, with the night it was taken on, the models it is
eligible for and the partition its night belongs to. Training code reads it
through :func:`load_split_manifest` instead of drawing its own random split,
so that every model sees the same partition and no exposure held out for one
model is used to train another.

The training and validation rows of a model are available through
:meth:`SplitManifest.select`. The reserved test exposures are counted but
their rows are not returned.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._core import sha256sum

#: Eligibility column of each model in the manifest.
MODEL_FLAGS = {
    "infovae": "eligible_infovae",
    "dark_ldm": "eligible_dark_ldm",
    "moon_ldm": "eligible_moon_ldm",
    "twilight_ldm": "eligible_twilight_ldm",
    "moon_mlp": "eligible_moon_mlp",
    "ks91": "eligible_ks91",
}
SPLIT_NAMES = ("train", "validation", "test")
_REQUIRED_COLUMNS = ["EXPID", "NIGHT", "flux_row", "split", *MODEL_FLAGS.values()]


class SplitManifestError(ValueError):
    """The split manifest is invalid, or the data do not match it."""


@dataclass(frozen=True)
class SplitSelection:
    """Training and validation exposures of one model.

    Attributes
    ----------
    model : str
        Key of ``MODEL_FLAGS``.
    train_rows, validation_rows : np.ndarray
        Rows of the flux array (``flux_row``), in ascending order.
    train_expids, validation_expids : np.ndarray
        EXPID of each of those rows.
    train_nights, validation_nights : np.ndarray
        NIGHT of each of those rows.
    n_test : int
        Number of eligible exposures reserved for testing.
    manifest_path, manifest_sha256 : str
        The manifest the selection was read from.
    split_version : str | None
        Identifier of the partition, when the manifest has a summary file.
    """

    model: str
    train_rows: np.ndarray
    validation_rows: np.ndarray
    train_expids: np.ndarray
    validation_expids: np.ndarray
    train_nights: np.ndarray
    validation_nights: np.ndarray
    n_test: int
    manifest_path: str
    manifest_sha256: str
    split_version: str | None = None

    @property
    def counts(self) -> dict:
        return {
            "train": int(len(self.train_rows)),
            "validation": int(len(self.validation_rows)),
            "reserved_test": int(self.n_test),
        }

    def provenance(self) -> dict:
        """JSON-serialisable record of the selection, for checkpoints."""
        return {
            "model": self.model,
            "split_manifest": {
                "path": self.manifest_path,
                "sha256": self.manifest_sha256,
                "split_version": self.split_version,
            },
            "counts": self.counts,
            "train_expids": [int(e) for e in self.train_expids],
            "validation_expids": [int(e) for e in self.validation_expids],
        }


class SplitManifest:
    """A validated split manifest. Create one with :func:`load_split_manifest`."""

    def __init__(self, table, path, sha256, split_version=None):
        self.table = table
        self.path = Path(path)
        self.sha256 = sha256
        self.split_version = split_version

    def __len__(self) -> int:
        return len(self.table)

    def select(self, model: str) -> SplitSelection:
        """Training and validation exposures of ``model``.

        The eligibility flag of the model is applied within the partition
        every exposure already has. Nothing is drawn at random.
        """
        if model not in MODEL_FLAGS:
            raise SplitManifestError(
                f"unknown model {model!r}; choose from {sorted(MODEL_FLAGS)}"
            )
        table = self.table
        eligible = table[MODEL_FLAGS[model]].to_numpy()
        split = table["split"].to_numpy()
        rows = {name: np.flatnonzero(eligible & (split == name)) for name in SPLIT_NAMES}
        for name in ("train", "validation"):
            if len(rows[name]) == 0:
                raise SplitManifestError(f"{model} has no {name} exposures in {self.path}")
        expid = table["EXPID"].to_numpy()
        night = table["NIGHT"].to_numpy()
        return SplitSelection(
            model=model,
            train_rows=rows["train"],
            validation_rows=rows["validation"],
            train_expids=expid[rows["train"]],
            validation_expids=expid[rows["validation"]],
            train_nights=night[rows["train"]],
            validation_nights=night[rows["validation"]],
            n_test=int(len(rows["test"])),
            manifest_path=str(self.path),
            manifest_sha256=self.sha256,
            split_version=self.split_version,
        )

    def check_alignment(self, metadata, n_spectra: int | None = None) -> None:
        """Confirm that ``metadata`` and a flux array follow the manifest.

        Row ``i`` of the metadata and of the flux array must be the exposure
        with ``flux_row == i``: the same EXPID on the same NIGHT.

        Raises
        ------
        SplitManifestError
            If the number of rows, an EXPID or a NIGHT differs.
        """
        n = len(self.table)
        if n_spectra is not None and n_spectra != n:
            raise SplitManifestError(
                f"the flux array has {n_spectra} rows but the manifest lists {n} exposures"
            )
        if len(metadata) != n:
            raise SplitManifestError(
                f"the metadata has {len(metadata)} rows but the manifest lists {n} exposures"
            )
        for column in ("EXPID", "NIGHT"):
            if column not in metadata.columns:
                raise SplitManifestError(f"the metadata has no {column} column")
            differs = metadata[column].to_numpy() != self.table[column].to_numpy()
            if differs.any():
                row = int(np.flatnonzero(differs)[0])
                raise SplitManifestError(
                    f"{column} differs from the manifest in {int(differs.sum())} rows, "
                    f"first at row {row}: metadata {metadata[column].iloc[row]}, "
                    f"manifest {self.table[column].iloc[row]}"
                )


def load_split_manifest(path) -> SplitManifest:
    """Read and validate a split manifest.

    Parameters
    ----------
    path : str | Path
        CSV with one row per exposure and at least the columns EXPID, NIGHT,
        flux_row, split and the ``eligible_*`` flags of ``MODEL_FLAGS``.

    Returns
    -------
    SplitManifest

    Raises
    ------
    SplitManifestError
        If a column is missing, an EXPID is repeated, ``flux_row`` is not
        0..N-1 in order, a split is not train, validation or test, a night
        is in more than one partition, or the file differs from the one its
        ``split_summary.json`` records.
    """
    import pandas as pd

    path = Path(path)
    table = pd.read_csv(path)
    missing = [c for c in _REQUIRED_COLUMNS if c not in table.columns]
    if missing:
        raise SplitManifestError(f"{path} lacks the columns {missing}")
    if len(table) == 0:
        raise SplitManifestError(f"{path} lists no exposures")
    if table[["EXPID", "NIGHT", "flux_row", "split"]].isna().any().any():
        raise SplitManifestError(f"{path} has missing values in EXPID, NIGHT, flux_row or split")
    if not table["EXPID"].is_unique:
        raise SplitManifestError(f"{path} lists an EXPID more than once")
    if not np.array_equal(table["flux_row"].to_numpy(), np.arange(len(table))):
        raise SplitManifestError(f"flux_row in {path} is not 0..{len(table) - 1} in order")
    unknown = sorted(set(table["split"]) - set(SPLIT_NAMES))
    if unknown:
        raise SplitManifestError(f"{path} has splits other than {SPLIT_NAMES}: {unknown}")
    if (table.groupby("NIGHT")["split"].nunique() > 1).any():
        raise SplitManifestError(f"{path} assigns a night to more than one partition")
    not_boolean = [c for c in MODEL_FLAGS.values() if table[c].dtype != bool]
    if not_boolean:
        raise SplitManifestError(f"{path}: columns {not_boolean} are not True/False")

    sha256 = sha256sum(path)
    split_version = None
    summary_path = path.with_name("split_summary.json")
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        split_version = summary.get("split_version")
        recorded = summary.get("outputs", {}).get(path.name, {}).get("sha256")
        if recorded is not None and recorded != sha256:
            raise SplitManifestError(f"{path} differs from the file recorded in {summary_path}")
    return SplitManifest(table, path, sha256, split_version)


def locate_by_expid(table, expids, nights=None) -> np.ndarray:
    """Positions in ``table`` of the exposures ``expids``, in that order.

    For tables that are not in the row order of the manifest, such as a
    subset of the metadata. Every EXPID must occur exactly once in the
    table; if ``nights`` is given, on the same NIGHT.

    Raises
    ------
    SplitManifestError
        If an EXPID is absent or repeated, or a NIGHT differs.
    """
    import pandas as pd

    if "EXPID" not in table.columns:
        raise SplitManifestError("the table has no EXPID column")
    if not table["EXPID"].is_unique:
        raise SplitManifestError("the table lists an EXPID more than once")
    position = pd.Series(np.arange(len(table)), index=table["EXPID"].to_numpy())
    found = position.reindex(np.asarray(expids))
    if found.isna().any():
        absent = np.asarray(expids)[found.isna().to_numpy()]
        raise SplitManifestError(
            f"{len(absent)} exposures of the manifest are not in the table, "
            f"e.g. EXPID {int(absent[0])}"
        )
    rows = found.to_numpy(dtype=np.int64)
    if nights is not None:
        if "NIGHT" not in table.columns:
            raise SplitManifestError("the table has no NIGHT column")
        differs = table["NIGHT"].to_numpy()[rows] != np.asarray(nights)
        if differs.any():
            raise SplitManifestError(
                f"NIGHT differs from the manifest for {int(differs.sum())} exposures, "
                f"e.g. EXPID {int(np.asarray(expids)[differs][0])}"
            )
    return rows


# -------------------------
# Loading the data of one model
# -------------------------

@dataclass(frozen=True)
class PartitionedData:
    """Training and validation data of one model, read through a manifest.

    ``train_flux`` and ``train_metadata`` hold the training exposures row for
    row, in ``flux_row`` order; likewise for validation. The reserved test
    exposures are not read. ``dataset`` is the :func:`describe_files` record
    of the files the data came from.
    """

    selection: SplitSelection
    train_flux: np.ndarray
    validation_flux: np.ndarray
    train_metadata: "pd.DataFrame"
    validation_metadata: "pd.DataFrame"
    dataset: dict


def _read_csv_exact(path):
    """Read a CSV, converting each number to the nearest float.

    pandas 3 always does this; the default parser of earlier versions can be
    off in the last digit and needs ``float_precision="round_trip"``.
    """
    import pandas as pd

    if int(pd.__version__.split(".")[0]) >= 3:
        return pd.read_csv(path)
    return pd.read_csv(path, float_precision="round_trip")


def load_flux(path) -> np.ndarray:
    """Flux array of a ``.npy`` file (memory-mapped) or a ``.npz`` file (key ``flux``)."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r")
    if path.suffix == ".npz":
        return np.load(path)["flux"]
    raise SplitManifestError(f"{path}: expected a .npy or .npz flux file")


def load_partitioned_data(manifest_path, model, flux_path, metadata_path) -> PartitionedData:
    """Training and validation spectra and metadata of ``model``.

    The metadata and the flux array must be in the row order of the manifest
    (row ``i`` is the exposure with ``flux_row == i``), which is checked by
    EXPID and NIGHT before anything is selected. The eligibility flag of the
    model is then applied within the existing partition: nothing is drawn at
    random, filtered or duplicated, and the metadata values are returned as
    stored.

    Raises
    ------
    SplitManifestError
        If the files do not match the manifest or each other, differ from
        the files their dataset summary records, or a selected spectrum is
        not finite.
    """
    manifest = load_split_manifest(manifest_path)
    metadata = _read_csv_exact(metadata_path)
    flux = load_flux(flux_path)
    if flux.ndim != 2:
        raise SplitManifestError(f"{flux_path}: expected a 2-D flux array, got {flux.shape}")
    manifest.check_alignment(metadata, n_spectra=flux.shape[0])
    selection = manifest.select(model)

    parts = {}
    for name, rows in (("train", selection.train_rows),
                       ("validation", selection.validation_rows)):
        spectra = np.ascontiguousarray(flux[rows])
        if not np.isfinite(spectra).all():
            raise SplitManifestError(f"{flux_path}: non-finite flux in the {name} exposures")
        parts[name] = (spectra, metadata.iloc[rows].reset_index(drop=True))
    return PartitionedData(
        selection=selection,
        train_flux=parts["train"][0],
        validation_flux=parts["validation"][0],
        train_metadata=parts["train"][1],
        validation_metadata=parts["validation"][1],
        dataset=describe_files(flux_path, metadata_path),
    )


# -------------------------
# Run provenance
# -------------------------

def describe_files(*paths) -> dict:
    """Hashes of data files and, for a prepared dataset, its identifier.

    If the directory of the first file holds a ``preparation_summary.json``,
    the dataset version is recorded and each file listed in that summary is
    compared with the hash recorded there.

    Raises
    ------
    SplitManifestError
        If a file differs from the one its dataset summary records.
    """
    files = {}
    for path in paths:
        path = Path(path)
        files[path.name] = {
            "path": str(path.resolve()),
            "sha256": sha256sum(path),
            "bytes": path.stat().st_size,
        }
    record = {"dataset_version": None, "files": files}
    summary_path = Path(paths[0]).with_name("preparation_summary.json")
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        record["dataset_version"] = summary.get("dataset_version")
        record["preparation_summary_sha256"] = sha256sum(summary_path)
        for name, entry in files.items():
            recorded = summary.get("outputs", {}).get(name, {}).get("sha256")
            if recorded is not None and recorded != entry["sha256"]:
                raise SplitManifestError(
                    f"{entry['path']} differs from the file recorded in {summary_path}"
                )
    return record


def git_revision() -> str | None:
    """Revision of the checkout this package is imported from, if it is one."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip() or None


def git_uncommitted_changes() -> bool | None:
    """Whether tracked source files of the checkout differ from its revision."""
    try:
        done = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--",
             ":(top)src", ":(top)scripts"],
            cwd=Path(__file__).resolve().parent, capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(done.stdout.strip())


def run_provenance(selection: SplitSelection, dataset: dict, *, seed, batch_size,
                   **extra) -> dict:
    """Record of what a training run used, for the checkpoint header.

    Combines the manifest selection (hash, counts, training and validation
    EXPIDs), the dataset hashes from :func:`describe_files`, the git
    revision, the random seed and the batch size. ``extra`` entries are
    added as given.
    """
    from .. import __version__

    return {
        **selection.provenance(),
        "dataset": dataset,
        "git_revision": git_revision(),
        "git_uncommitted_changes": git_uncommitted_changes(),
        "desisky_version": __version__,
        "seed": int(seed),
        "batch_size": int(batch_size),
        **extra,
    }
