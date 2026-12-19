# SPDX-FileCopyrightText: 2025-present MatthewDowicz <mjdowicz@gmail.com>
#
# SPDX-License-Identifier: MIT

"""
Tests for scripts/prepare_loa_paper.py on a small synthetic stack: the sample
selection, the regime and eligibility flags, the pairing of spectra with
metadata and the files the command line writes.

The solar flux table and the eclipse catalogue are built here, so no network
access is needed.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("astropy")
from astropy.time import Time, TimeDelta

from desisky.data import load_eclipse_catalog, sha256sum

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_loa_paper.py"
_spec = importlib.util.spec_from_file_location("prepare_loa_paper", SCRIPT)
prep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prep)

# The partial eclipse of 2021 November 19, verbatim from the NASA catalogue.
# First penumbral contact is near 06:02 UTC and first umbral contact near
# 07:19 UTC; greatest eclipse is near 09:03 UTC.
CATALOG_LINE = (
    "09699   2021 Nov 19  09:04:06     73    270  126   P   -t  -0.4552  "
    "2.0720  0.9742  361.5  208.4    -     19N  139W"
)
CATALOG_FIRST_ROW = 9705   # the loader skips this many lines

DARK = dict(SUNALT=-40.0, MOONALT=-30.0, MOONFRAC=0.2, MOONSEP=120.0, SUNSEP=130.0)
MOON = dict(SUNALT=-40.0, MOONALT=40.0, MOONFRAC=0.9, MOONSEP=60.0, SUNSEP=130.0)
TWILIGHT = dict(SUNALT=-15.0, MOONALT=-30.0, MOONFRAC=0.2, MOONSEP=120.0, SUNSEP=90.0)

# One entry per source row: (label, start in UTC, overrides). The label is
# only used to look rows up in the tests.
ROWS = [
    ("dark", "2021-03-10T05:00:00", DARK),
    ("zero transparency", "2021-03-10T06:00:00", {**DARK, "TRANSPARENCY_GFA": 0.0}),
    ("missing transparency", "2021-03-10T07:00:00", {**DARK, "TRANSPARENCY_GFA": np.nan}),
    ("dark without solar flux", "2021-05-08T05:00:00", DARK),
    ("twilight without solar flux", "2021-05-08T11:00:00", TWILIGHT),
    ("moon", "2021-03-11T05:00:00", MOON),
    ("moon at the limits", "2021-03-11T06:00:00", {**MOON, "MOONSEP": 90.0, "OBSALT": 31.0}),
    ("moon at low altitude", "2021-03-11T07:00:00", {**MOON, "OBSALT": 25.0}),
    ("moon in penumbra", "2021-11-19T06:20:00", MOON),
    ("moon in umbra", "2021-11-19T08:50:00", MOON),
    ("twilight at the limits", "2021-03-12T11:30:00",
     {**TWILIGHT, "MOONALT": -5.0, "SUNSEP": 110.0}),
    ("moon near the horizon", "2021-03-12T05:00:00", {**DARK, "MOONALT": 0.0}),
    ("twilight far from the sun", "2021-03-12T11:40:00", {**TWILIGHT, "SUNSEP": 120.0}),
    ("moon without V", "2021-03-13T05:00:00", {**MOON, "SKY_MAG_V_SPEC": np.nan}),
    ("dark in June 2021", "2021-06-07T05:00:00", DARK),
]
LABELS = [label for label, _, _ in ROWS]
EXCLUDED = ["zero transparency", "missing transparency", "dark without solar flux"]
KEPT = [label for label in LABELS if label not in EXCLUDED]

EXPECTED_REGIME = {
    "dark": "dark",
    "twilight without solar flux": "twilight",
    "moon": "moon",
    "moon at the limits": "moon",
    "moon at low altitude": "moon",
    "moon in penumbra": "moon",
    "moon in umbra": "moon",
    "twilight at the limits": "twilight",
    "moon near the horizon": "unassigned",
    "twilight far from the sun": "unassigned",
    "moon without V": "moon",
    "dark in June 2021": "dark",
}
EXPECTED_ELIGIBLE = {
    "eligible_infovae": KEPT,
    "eligible_dark_ldm": ["dark", "dark in June 2021"],
    "eligible_moon_ldm": [
        "moon", "moon at the limits", "moon at low altitude", "moon without V",
    ],
    "eligible_twilight_ldm": ["twilight without solar flux", "twilight at the limits"],
    "eligible_moon_mlp": [
        "moon", "moon at the limits", "moon at low altitude", "moon in penumbra",
        "moon in umbra",
    ],
    "eligible_ks91": ["moon", "moon at the limits"],
}
# What EXPECTED in the script would hold for this stack.
EXPECTED_COUNTS = {
    "source exposures": 15,
    "excluded: TRANSPARENCY_GFA not finite": 1,
    "excluded: TRANSPARENCY_GFA <= 0": 1,
    "excluded: Dark without SOLFLUX (EXPID)": [1003],
    "retained without SOLFLUX (not Dark)": 1,
    "formerly excluded nights retained": 1,
    "master exposures": 12,
    "dark": 2,
    "moon": 6,
    "twilight": 2,
    "unassigned": 2,
    "eligible_moon_ldm": 4,
    "eligible_moon_mlp": 5,
    "eligible_ks91": 2,
    "eclipse overlaps": 2,
    "eclipse overlaps in Moon": 2,
}


def make_metadata():
    records = []
    for i, (_, start, overrides) in enumerate(ROWS):
        time = Time(start, scale="utc")
        # Twelve hours earlier falls on the calendar date the night began.
        night = (time - TimeDelta(0.5, format="jd")).strftime("%Y%m%d")
        record = {
            "NIGHT": int(night), "EXPID": 1000 + i, "MJD": time.mjd,
            "EXPTIME": 600.0, "TILERA": 150.0 + i, "TILEDEC": 2.0 + i,
            "TRANSPARENCY_GFA": 0.9, "OBSALT": 60.0, "SURVEY": "main",
            "SKY_MAG_V_SPEC": 21.0 + 0.01 * i, "SKY_MAG_G_SPEC": 21.5 + 0.01 * i,
            "SKY_MAG_R_SPEC": 20.8 + 0.01 * i, "SKY_MAG_Z_SPEC": 19.2 + 0.01 * i,
        }
        record.update(overrides)
        records.append(record)
    return pd.DataFrame(records)


def make_flux(n):
    """Spectra whose first pixel is the source row."""
    ramp = np.linspace(0.0, 0.5, prep.N_WAVELENGTH)
    return (np.arange(n)[:, None] + ramp).astype(np.float32)


def make_solar_table():
    """Daily measurements at 20:00 UTC, with none from May 6 to May 10, 2021."""
    days = pd.date_range("2021-03-01 20:00", "2021-12-01 20:00", freq="D")
    days = days[(days < "2021-05-06") | (days > "2021-05-11")]
    return pd.DataFrame({
        "datetime": days,
        "fluxobsflux": 70.0 + np.arange(len(days)) % 40,
    })


@pytest.fixture(scope="module")
def catalog_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("eclipse") / "catalog.txt"
    path.write_text("\n" * CATALOG_FIRST_ROW + CATALOG_LINE + "\n")
    return path


@pytest.fixture(scope="module")
def eclipses(catalog_path):
    return load_eclipse_catalog(catalog_path=catalog_path, download=False)


@pytest.fixture(scope="module")
def prepared(eclipses):
    metadata = make_metadata()
    return prep.prepare(metadata, make_flux(len(metadata)), make_solar_table(), eclipses)


def labels_where(manifest, mask):
    return [LABELS[row] for row in manifest.loc[mask, "source_row"]]


class TestSelection:
    def test_excludes_only_bad_transparency_and_dark_without_solar_flux(self, prepared):
        _, _, manifest, cutflow = prepared
        assert labels_where(manifest, slice(None)) == KEPT
        assert cutflow["excluded: TRANSPARENCY_GFA not finite"] == 1
        assert cutflow["excluded: TRANSPARENCY_GFA <= 0"] == 1
        assert cutflow["excluded: Dark without SOLFLUX (EXPID)"] == [1003]
        assert cutflow["retained without SOLFLUX (EXPID)"] == [1004]
        assert cutflow["formerly excluded nights retained"] == 1
        assert cutflow["master exposures"] == len(KEPT)

    def test_spectra_stay_paired_with_metadata(self, prepared):
        metadata, flux, manifest, _ = prepared
        source = make_metadata()
        rows = manifest["source_row"].to_numpy()
        assert np.array_equal(flux[:, 0], rows)
        assert np.array_equal(flux, make_flux(len(source))[rows])
        assert flux.dtype == np.float32
        assert metadata["EXPID"].tolist() == source["EXPID"].iloc[rows].tolist()
        assert manifest["EXPID"].tolist() == metadata["EXPID"].tolist()
        assert manifest["flux_row"].tolist() == list(range(len(rows)))
        assert (np.diff(rows) > 0).all()

    def test_regimes(self, prepared):
        _, _, manifest, _ = prepared
        found = dict(zip(labels_where(manifest, slice(None)), manifest["regime"]))
        assert found == EXPECTED_REGIME

    @pytest.mark.parametrize("flag", prep.ELIGIBILITY)
    def test_eligibility(self, prepared, flag):
        _, _, manifest, _ = prepared
        assert labels_where(manifest, manifest[flag]) == EXPECTED_ELIGIBLE[flag]

    def test_eclipse_exposures(self, prepared):
        metadata, _, manifest, _ = prepared
        by_label = manifest.set_index(pd.Index(labels_where(manifest, slice(None))))
        assert labels_where(manifest, manifest["eclipse_overlap"]) == [
            "moon in penumbra", "moon in umbra",
        ]
        # Overlap, not a non-zero umbral fraction, removes an exposure from
        # the Moon LDM and the KS91 comparison.
        assert by_label.loc["moon in penumbra", "ECLIPSE_FRAC"] == 0.0
        assert 0.5 < by_label.loc["moon in umbra", "ECLIPSE_FRAC"] <= 1.0
        assert np.array_equal(metadata["ECLIPSE_FRAC"], manifest["ECLIPSE_FRAC"])
        assert np.array_equal(metadata["ECLIPSE_OVERLAP"], manifest["eclipse_overlap"])

    def test_manifest_has_no_partition_labels(self, prepared):
        _, _, manifest, _ = prepared
        assert list(manifest.columns) == prep.MANIFEST_COLUMNS

    def test_counts_match_expectation(self, prepared):
        _, _, manifest, cutflow = prepared
        checks = prep.compare_with_expected(
            cutflow, prep.count_exposures(manifest), EXPECTED_COUNTS,
        )
        assert [c["check"] for c in checks if not c["passed"]] == []


class TestEnrichment:
    def test_derived_columns_are_recomputed(self, prepared, eclipses):
        stale = make_metadata().assign(
            ECLIPSE_FRAC=0.77, ECLIPSE_OVERLAP=True, SOLFLUX=-1.0,
            GALLON=999.0, ECLLAT=999.0, V=0.0, g=0.0,
        )
        metadata, _, manifest, _ = prep.prepare(
            stale, make_flux(len(stale)), make_solar_table(), eclipses,
        )
        pd.testing.assert_frame_equal(metadata, prepared[0])
        pd.testing.assert_frame_equal(manifest, prepared[2])

    def test_aliases_and_solar_flux(self, prepared):
        metadata = prepared[0]
        for alias, column in prep.MAG_ALIASES.items():
            assert metadata[alias].equals(metadata[column])
        missing = metadata["SOLFLUX"].isna()
        assert metadata.loc[missing, "EXPID"].tolist() == [1004]
        assert metadata.loc[~missing, "SOLFLUX"].between(70, 110).all()

    @pytest.mark.parametrize("change", [
        lambda m: m.drop(columns="EXPTIME"),
        lambda m: m.assign(EXPTIME=np.where(m.index == 2, np.nan, m["EXPTIME"])),
        lambda m: m.assign(MJD=np.where(m.index == 2, np.nan, m["MJD"])),
        lambda m: m.drop(columns="SKY_MAG_V_SPEC"),
        lambda m: m.assign(EXPID=1000),
        lambda m: m.iloc[:-1],
    ], ids=["no EXPTIME", "missing EXPTIME", "missing MJD", "no V magnitude",
            "repeated EXPID", "fewer rows than spectra"])
    def test_unusable_metadata_is_an_error(self, eclipses, change):
        metadata = make_metadata()
        with pytest.raises(prep.PreparationError):
            prep.prepare(
                change(metadata), make_flux(len(metadata)), make_solar_table(), eclipses,
            )

    def test_wrong_wavelength_grid_is_an_error(self, eclipses):
        metadata = make_metadata()
        with pytest.raises(prep.PreparationError, match="expected"):
            prep.prepare(
                metadata, make_flux(len(metadata))[:, :-1], make_solar_table(), eclipses,
            )

    def test_solar_table_matching_nothing_is_an_error(self, eclipses):
        metadata = make_metadata()
        solar = make_solar_table().assign(
            datetime=lambda t: t["datetime"] - pd.Timedelta(days=4000)
        )
        with pytest.raises(prep.PreparationError, match="solar flux"):
            prep.prepare(metadata, make_flux(len(metadata)), solar, eclipses)


class TestCommandLine:
    @pytest.fixture
    def arguments(self, tmp_path, catalog_path, monkeypatch):
        metadata = make_metadata()
        metadata.to_csv(tmp_path / "meta.csv", index=False)
        np.save(tmp_path / "flux.npy", make_flux(len(metadata)))
        make_solar_table().to_csv(tmp_path / "solar.csv", index=False)
        monkeypatch.setattr(prep, "EXPECTED", EXPECTED_COUNTS)
        return [
            "--meta-path", str(tmp_path / "meta.csv"),
            "--flux-path", str(tmp_path / "flux.npy"),
            "--solar-flux-path", str(tmp_path / "solar.csv"),
            "--eclipse-catalog-path", str(catalog_path),
            "--output-dir", str(tmp_path / "dataset"),
        ]

    def test_writes_a_verified_dataset(self, arguments, tmp_path):
        prep.main(arguments)
        out = tmp_path / "dataset"
        assert sorted(p.name for p in out.iterdir()) == sorted(prep.OUTPUT_FILES)

        flux = np.load(out / "flux_clean.npy")
        with np.load(out / "flux_clean.npz") as archive:
            assert archive.files == ["flux"]
            assert np.array_equal(archive["flux"], flux)
        metadata = pd.read_csv(out / "metadata_clean.csv")
        manifest = pd.read_csv(out / "sample_manifest.csv")
        moon = pd.read_csv(out / "metadata_moon.csv")
        assert flux.shape == (len(KEPT), prep.N_WAVELENGTH) and flux.dtype == np.float32
        assert np.array_equal(flux[:, 0], manifest["source_row"])
        assert manifest["EXPID"].tolist() == metadata["EXPID"].tolist()
        assert moon["EXPID"].tolist() == manifest.loc[
            manifest["eligible_moon_mlp"], "EXPID"
        ].tolist()

        summary = json.loads((out / "preparation_summary.json").read_text())
        for name, record in summary["outputs"].items():
            assert record["sha256"] == sha256sum(out / name)
        assert summary["inputs"]["flux"]["sha256"] == sha256sum(tmp_path / "flux.npy")
        assert summary["counts"]["master"] == {"exposures": len(KEPT), "nights": 7}
        assert summary["counts"]["eligibility"]["eligible_ks91"]["exposures"] == 2
        assert all(check["passed"] for check in summary["expected_counts"])

    def test_refuses_to_overwrite(self, arguments, tmp_path):
        prep.main(arguments)
        before = sha256sum(tmp_path / "dataset" / "metadata_clean.csv")
        with pytest.raises(prep.PreparationError, match="already holds"):
            prep.main(arguments)
        assert sha256sum(tmp_path / "dataset" / "metadata_clean.csv") == before

    def test_writes_nothing_if_counts_differ(self, arguments, tmp_path, monkeypatch):
        monkeypatch.setattr(prep, "EXPECTED", {**EXPECTED_COUNTS, "master exposures": 13})
        with pytest.raises(prep.PreparationError, match="nothing was written"):
            prep.main(arguments)
        assert not (tmp_path / "dataset").exists()
