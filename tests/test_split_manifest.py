# SPDX-FileCopyrightText: 2025-present MatthewDowicz <mjdowicz@gmail.com>
#
# SPDX-License-Identifier: MIT

"""
Tests for the split manifest: validation of the file, the training and
validation rows of each model, alignment with the data, the join by EXPID and
the loader that returns one model's training and validation data.
"""

import json

import numpy as np
import pandas as pd
import pytest

from desisky.data import (
    SplitManifestError,
    load_split_manifest,
    locate_by_expid,
    sha256sum,
)
from desisky.data._manifest import (
    MODEL_FLAGS,
    describe_files,
    load_partitioned_data,
    run_provenance,
)


def rows_of(flux):
    """Row number of each spectrum of the fixture dataset."""
    return np.rint(flux[:, 0] * 128).astype(int)


def write(table, path):
    table.to_csv(path, index=False)
    return path


class TestLoading:
    def test_reads_a_valid_manifest(self, partitioned_dataset):
        manifest = load_split_manifest(partitioned_dataset.manifest)
        assert len(manifest) == 90
        assert manifest.sha256 == sha256sum(partitioned_dataset.manifest)
        assert manifest.split_version is None

    @pytest.mark.parametrize("damage, message", [
        (lambda t: t.drop(columns="eligible_moon_ldm"), "lacks the columns"),
        (lambda t: t.drop(columns="split"), "lacks the columns"),
        (lambda t: t.assign(EXPID=t["EXPID"].where(t.index != 3, t["EXPID"][2])),
         "more than once"),
        (lambda t: t.iloc[::-1], "flux_row"),
        (lambda t: t.assign(flux_row=t["flux_row"] + 1), "flux_row"),
        (lambda t: t.assign(split=t["split"].where(t.index != 0, "holdout")), "other than"),
        (lambda t: t.assign(split=t["split"].where(t.index != 0, "test")),
         "more than one partition"),
        (lambda t: t.assign(eligible_infovae="yes"), "not True/False"),
        (lambda t: t.assign(NIGHT=t["NIGHT"].where(t.index != 0)), "missing values"),
        (lambda t: t.iloc[:0], "no exposures"),
    ], ids=["no flag column", "no split column", "repeated EXPID", "reversed rows",
            "flux_row offset", "unknown split", "night in two partitions",
            "flag not boolean", "missing night", "empty"])
    def test_rejects_an_invalid_manifest(self, partitioned_dataset, damage, message):
        path = write(damage(partitioned_dataset.manifest_table),
                     partitioned_dataset.directory / "bad.csv")
        with pytest.raises(SplitManifestError, match=message):
            load_split_manifest(path)

    def test_checks_the_file_against_its_summary(self, partitioned_dataset):
        summary = partitioned_dataset.directory / "split_summary.json"
        summary.write_text(json.dumps({
            "split_version": "fixture-v1",
            "outputs": {"split_manifest.csv": {
                "sha256": sha256sum(partitioned_dataset.manifest)}},
        }))
        assert load_split_manifest(partitioned_dataset.manifest).split_version == "fixture-v1"
        edited = partitioned_dataset.manifest_table.assign(source_row=0)
        write(edited, partitioned_dataset.manifest)
        with pytest.raises(SplitManifestError, match="differs from the file recorded"):
            load_split_manifest(partitioned_dataset.manifest)


class TestSelection:
    @pytest.mark.parametrize("model, n_train, n_validation, n_test", [
        ("infovae", 60, 15, 15), ("dark_ldm", 20, 5, 5), ("moon_ldm", 20, 5, 5),
        ("twilight_ldm", 20, 5, 5), ("moon_mlp", 20, 5, 5), ("ks91", 20, 5, 5),
    ])
    def test_rows_are_the_flag_within_the_partition(
            self, partitioned_dataset, model, n_train, n_validation, n_test):
        table = partitioned_dataset.manifest_table
        selection = load_split_manifest(partitioned_dataset.manifest).select(model)
        assert selection.counts == {
            "train": n_train, "validation": n_validation, "reserved_test": n_test,
        }
        flag = table[MODEL_FLAGS[model]]
        for name, rows, expids, nights in [
            ("train", selection.train_rows, selection.train_expids, selection.train_nights),
            ("validation", selection.validation_rows, selection.validation_expids,
             selection.validation_nights),
        ]:
            expected = table[flag & (table["split"] == name)]
            assert rows.tolist() == expected["flux_row"].tolist()
            assert expids.tolist() == expected["EXPID"].tolist()
            assert nights.tolist() == expected["NIGHT"].tolist()

    def test_test_exposures_are_counted_but_not_returned(self, partitioned_dataset):
        table = partitioned_dataset.manifest_table
        selection = load_split_manifest(partitioned_dataset.manifest).select("infovae")
        test_expids = set(table.loc[table["split"] == "test", "EXPID"])
        returned = set(selection.train_expids) | set(selection.validation_expids)
        assert selection.n_test == len(test_expids) == 15
        assert not returned & test_expids
        assert not set(selection.train_expids) & set(selection.validation_expids)
        assert not set(selection.train_nights) & set(selection.validation_nights)
        record = selection.provenance()
        recorded = set(record["train_expids"]) | set(record["validation_expids"])
        assert recorded == returned and json.dumps(record)

    def test_unknown_model_and_empty_partition_are_errors(self, partitioned_dataset):
        manifest = load_split_manifest(partitioned_dataset.manifest)
        with pytest.raises(SplitManifestError, match="unknown model"):
            manifest.select("dark")
        no_validation = partitioned_dataset.manifest_table.assign(
            split=lambda t: t["split"].replace("validation", "train"))
        path = write(no_validation, partitioned_dataset.directory / "no_validation.csv")
        with pytest.raises(SplitManifestError, match="no validation exposures"):
            load_split_manifest(path).select("dark_ldm")


class TestAlignment:
    def test_matching_metadata_passes(self, partitioned_dataset):
        manifest = load_split_manifest(partitioned_dataset.manifest)
        manifest.check_alignment(partitioned_dataset.table, n_spectra=90)

    @pytest.mark.parametrize("change, n_spectra, message", [
        (lambda t: t, 89, "flux array has 89 rows"),
        (lambda t: t.iloc[:-1], 90, "metadata has 89 rows"),
        (lambda t: t.iloc[::-1].reset_index(drop=True), 90, "EXPID differs"),
        (lambda t: t.assign(NIGHT=t["NIGHT"].where(t.index != 7, 20230101)), 90,
         "NIGHT differs from the manifest in 1 rows, first at row 7"),
        (lambda t: t.drop(columns="NIGHT"), 90, "no NIGHT column"),
    ], ids=["fewer spectra", "fewer rows", "reordered", "another night", "no NIGHT"])
    def test_mismatch_is_an_error(self, partitioned_dataset, change, n_spectra, message):
        manifest = load_split_manifest(partitioned_dataset.manifest)
        with pytest.raises(SplitManifestError, match=message):
            manifest.check_alignment(change(partitioned_dataset.table), n_spectra=n_spectra)


class TestJoinByExpid:
    def test_finds_rows_of_a_table_in_another_order(self, partitioned_dataset):
        moon = pd.read_csv(partitioned_dataset.metadata_moon)
        selection = load_split_manifest(partitioned_dataset.manifest).select("moon_mlp")
        assert moon["EXPID"].tolist() != sorted(moon["EXPID"])
        rows = locate_by_expid(moon, selection.train_expids, selection.train_nights)
        assert moon["EXPID"].to_numpy()[rows].tolist() == selection.train_expids.tolist()

    def test_missing_repeated_or_moved_exposures_are_errors(self, partitioned_dataset):
        moon = pd.read_csv(partitioned_dataset.metadata_moon)
        selection = load_split_manifest(partitioned_dataset.manifest).select("moon_mlp")
        expids, nights = selection.train_expids, selection.train_nights
        with pytest.raises(SplitManifestError, match="not in the table"):
            locate_by_expid(moon[moon["EXPID"] != expids[0]], expids, nights)
        with pytest.raises(SplitManifestError, match="more than once"):
            locate_by_expid(pd.concat([moon, moon.iloc[:1]]), expids, nights)
        with pytest.raises(SplitManifestError, match="NIGHT differs"):
            locate_by_expid(moon.assign(NIGHT=moon["NIGHT"] + 1), expids, nights)


class TestPartitionedData:
    @pytest.mark.parametrize("flux_file", ["flux_npy", "flux_npz"])
    @pytest.mark.parametrize("model", ["infovae", "dark_ldm", "twilight_ldm"])
    def test_returns_exactly_the_training_and_validation_rows(
            self, partitioned_dataset, flux_file, model):
        data = load_partitioned_data(
            partitioned_dataset.manifest, model,
            getattr(partitioned_dataset, flux_file), partitioned_dataset.metadata)
        table = partitioned_dataset.manifest_table
        flag = table[MODEL_FLAGS[model]]
        for name, flux, metadata in [
            ("train", data.train_flux, data.train_metadata),
            ("validation", data.validation_flux, data.validation_metadata),
        ]:
            expected = table[flag & (table["split"] == name)]
            assert rows_of(flux).tolist() == expected["flux_row"].tolist()
            assert np.array_equal(flux, partitioned_dataset.flux[expected["flux_row"]])
            assert metadata["EXPID"].tolist() == expected["EXPID"].tolist()
            # the metadata values are the stored ones
            stored = partitioned_dataset.table.iloc[expected["flux_row"]]
            assert np.array_equal(metadata["SOLFLUX"], stored["SOLFLUX"])
        test_rows = set(table.loc[table["split"] == "test", "flux_row"])
        assert not (set(rows_of(data.train_flux)) | set(rows_of(data.validation_flux))) & test_rows
        assert data.dataset["files"]["metadata_clean.csv"]["sha256"] == sha256sum(
            partitioned_dataset.metadata)

    def test_bad_values_matter_only_in_the_rows_that_are_read(self, partitioned_dataset):
        table = partitioned_dataset.manifest_table
        flux = partitioned_dataset.flux.copy()
        flux[int(table.index[table["split"] == "test"][0]), 5] = np.nan
        np.save(partitioned_dataset.flux_npy, flux)
        load_partitioned_data(partitioned_dataset.manifest, "infovae",
                              partitioned_dataset.flux_npy, partitioned_dataset.metadata)
        flux[int(table.index[table["split"] == "validation"][0]), 5] = np.nan
        np.save(partitioned_dataset.flux_npy, flux)
        with pytest.raises(SplitManifestError, match="non-finite flux in the validation"):
            load_partitioned_data(partitioned_dataset.manifest, "infovae",
                                  partitioned_dataset.flux_npy, partitioned_dataset.metadata)

    def test_misaligned_files_are_rejected(self, partitioned_dataset):
        shuffled = partitioned_dataset.table.sample(frac=1.0, random_state=0)
        write(shuffled, partitioned_dataset.metadata)
        with pytest.raises(SplitManifestError, match="differs from the manifest"):
            load_partitioned_data(partitioned_dataset.manifest, "infovae",
                                  partitioned_dataset.flux_npy, partitioned_dataset.metadata)

    def test_files_must_match_their_dataset_summary(self, partitioned_dataset):
        summary = partitioned_dataset.directory / "preparation_summary.json"
        summary.write_text(json.dumps({
            "dataset_version": "fixture-data-v1",
            "outputs": {
                "flux_clean.npy": {"sha256": sha256sum(partitioned_dataset.flux_npy)},
                "metadata_clean.csv": {"sha256": sha256sum(partitioned_dataset.metadata)},
            },
        }))
        record = describe_files(partitioned_dataset.flux_npy, partitioned_dataset.metadata)
        assert record["dataset_version"] == "fixture-data-v1"
        np.save(partitioned_dataset.flux_npy, partitioned_dataset.flux + 1)
        with pytest.raises(SplitManifestError, match="differs from the file recorded"):
            load_partitioned_data(partitioned_dataset.manifest, "infovae",
                                  partitioned_dataset.flux_npy, partitioned_dataset.metadata)

    def test_provenance_record(self, partitioned_dataset):
        data = load_partitioned_data(
            partitioned_dataset.manifest, "moon_ldm",
            partitioned_dataset.flux_npy, partitioned_dataset.metadata)
        record = run_provenance(data.selection, data.dataset, seed=7, batch_size=16,
                                preprocessing={"fitted_on": "train"})
        assert record["split_manifest"]["sha256"] == sha256sum(partitioned_dataset.manifest)
        assert record["counts"] == {"train": 20, "validation": 5, "reserved_test": 5}
        assert record["train_expids"] == data.selection.train_expids.tolist()
        assert record["seed"] == 7 and record["batch_size"] == 16
        assert record["preprocessing"] == {"fitted_on": "train"}
        assert "git_revision" in record and json.dumps(record)
