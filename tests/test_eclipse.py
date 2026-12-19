# SPDX-FileCopyrightText: 2025-present MatthewDowicz <mjdowicz@gmail.com>
#
# SPDX-License-Identifier: MIT

"""
Tests for the lunar eclipse calculations: catalogue time scale, the fraction
of the Moon inside the umbra, exposure averaging and the eclipse overlap flag.

The catalogue used here is four lines of the NASA Five Millennium Canon of
Lunar Eclipses written to a temporary file, so no network access is needed.
"""

import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("astropy")
from astropy.time import Time

from desisky.data import (
    compute_eclipse_fraction,
    compute_eclipse_overlap,
    load_eclipse_catalog,
)
from desisky.data._enrich import _disk_overlap_fraction

REPO_ROOT = Path(__file__).resolve().parents[1]
PREPARE_SCRIPT = REPO_ROOT / "scripts" / "prepare_training_data.py"

# Catalogue lines, verbatim: a deep partial eclipse, a total eclipse, a
# penumbral eclipse and a total eclipse whose totality exceeds 100 minutes.
CATALOG_LINES = [
    "09699   2021 Nov 19  09:04:06     73    270  126   P   -t  -0.4552  2.0720  0.9742  361.5  208.4    -     19N  139W",
    "09700   2022 May 16  04:12:42     73    276  131   T-  p-  -0.2532  2.3726  1.4137  318.7  207.2   84.9   19S   64W",
    "09702   2023 May 05  17:24:05     73    288  141   N   h-  -1.0349  0.9636 -0.0457  257.5    -      -     17S   98E",
    "09716   2029 Jun 26  03:23:22     77    364  130   T+  pp   0.0124  2.8266  1.8436  335.1  219.5  101.9   23S   50W",
]
CATALOG_FIRST_ROW = 9705   # the loader skips this many lines

MINUTE = 1.0 / 1440.0
SECOND = 1.0 / 86400.0
MOON_RADIUS = 0.2725076    # Earth equatorial radii


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    """Eclipse catalogue parsed from a file holding ``CATALOG_LINES``."""
    path = tmp_path_factory.mktemp("eclipse") / "catalog.txt"
    path.write_text("\n" * CATALOG_FIRST_ROW + "\n".join(CATALOG_LINES) + "\n")
    return load_eclipse_catalog(catalog_path=path, download=False)


def event(catalog, date):
    """The catalogue row of the eclipse on ``date`` (e.g. "2021 Nov 19")."""
    rows = catalog[catalog["Calendar_Date"].str.strip() == date]
    assert len(rows) == 1
    return rows.iloc[0]


def utc_mjd(iso):
    return Time(iso, scale="utc").mjd


def instants(catalog, mjd):
    """ECLIPSE_FRAC at single instants (no exposure time)."""
    frame = pd.DataFrame({"MJD": np.atleast_1d(mjd).astype(float)})
    return compute_eclipse_fraction(frame, eclipse_df=catalog)


def grid_overlap_fraction(distance, r_umbra, n=1201):
    """Covered fraction of a unit disk, by counting cells of a fine grid."""
    x = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    xx, yy = np.meshgrid(x, x)
    moon = xx ** 2 + yy ** 2 <= 1.0
    covered = moon & ((xx - distance) ** 2 + yy ** 2 <= r_umbra ** 2)
    return covered.sum() / moon.sum()


# ---------------------------------------------------------------------------
# Catalogue times
# ---------------------------------------------------------------------------

class TestEclipseCatalogTimes:
    """Catalogue times are converted from Terrestrial Time to UTC."""

    @pytest.mark.parametrize("date, utc", [
        # tabulated 09:04:06 and 04:12:42 TT; TT - UTC = 32.184 s + 37 s
        ("2021 Nov 19", "2021-11-19T09:02:56.816"),
        ("2022 May 16", "2022-05-16T04:11:32.816"),
    ])
    def test_greatest_eclipse_is_utc(self, catalog, date, utc):
        """MJD is greatest eclipse in UTC, 69.184 s before the tabulated TT."""
        row = event(catalog, date)

        assert row["MJD"] == pytest.approx(utc_mjd(utc), abs=1e-3 * SECOND)
        assert (row["MJD_TT"] - row["MJD"]) / SECOND == pytest.approx(69.184, abs=1e-3)

    @pytest.mark.parametrize("date, contact, utc", [
        ("2021 Nov 19", "P1", "2021-11-19T06:02:11.816"),
        ("2021 Nov 19", "U1", "2021-11-19T07:18:44.816"),
        ("2021 Nov 19", "U4", "2021-11-19T10:47:08.816"),
        ("2021 Nov 19", "P4", "2021-11-19T12:03:41.816"),
        ("2022 May 16", "U1", "2022-05-16T02:27:56.816"),
        ("2022 May 16", "U2", "2022-05-16T03:29:05.816"),
        ("2022 May 16", "U3", "2022-05-16T04:53:59.816"),
        ("2022 May 16", "U4", "2022-05-16T05:55:08.816"),
    ])
    def test_contact_times_are_utc(self, catalog, date, contact, utc):
        """Contacts sit half a duration either side of UTC greatest eclipse."""
        row = event(catalog, date)

        assert row[contact] == pytest.approx(utc_mjd(utc), abs=1e-3 * SECOND)

    def test_totality_longer_than_100_minutes_is_read_in_full(self, catalog):
        """A three-digit duration is not truncated to its last digits."""
        row = event(catalog, "2029 Jun 26")

        assert row["Dur_Total"] == 101.9
        assert (row["U3"] - row["U2"]) / MINUTE == pytest.approx(101.9, abs=1e-6)

    def test_missing_contacts_are_nan(self, catalog):
        """Partial eclipses have no U2/U3; penumbral ones no umbral contact."""
        partial = event(catalog, "2021 Nov 19")
        penumbral = event(catalog, "2023 May 05")

        assert np.isnan(partial[["U2", "U3"]].astype(float)).all()
        assert np.isfinite(partial[["P1", "U1", "U4", "P4"]].astype(float)).all()
        assert np.isnan(penumbral[["U1", "U2", "U3", "U4"]].astype(float)).all()
        assert np.isfinite(penumbral[["P1", "P4"]].astype(float)).all()


# ---------------------------------------------------------------------------
# Disk geometry
# ---------------------------------------------------------------------------

class TestDiskOverlap:
    """Area of the Moon's disk covered by a larger circular shadow."""

    @pytest.mark.parametrize("distance, r_umbra", [
        (1.9, 2.6), (2.6, 2.6), (3.2, 2.6), (3.55, 2.6), (1.9, 2.757), (3.0, 2.757),
    ])
    def test_matches_grid_integration(self, distance, r_umbra):
        """The closed form agrees with counting covered grid cells."""
        fraction = _disk_overlap_fraction(np.array([distance]), r_umbra)[0]

        assert 0.0 < fraction < 1.0
        assert fraction == pytest.approx(grid_overlap_fraction(distance, r_umbra), abs=2e-3)

    def test_limits(self):
        """0 once the disks separate, 1 once the Moon is fully inside."""
        r_umbra = 2.6
        distance = np.array([0.0, 1.0, 1.6, 3.6, 3.7, 10.0])

        fraction = _disk_overlap_fraction(distance, r_umbra)

        np.testing.assert_array_equal(fraction, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

    def test_decreases_with_distance(self):
        """Coverage falls steadily between internal and external contact."""
        distance = np.linspace(1.6, 3.6, 401)

        fraction = _disk_overlap_fraction(distance, 2.6)

        assert (np.diff(fraction) < 0).all()
        assert fraction[0] == pytest.approx(1.0, abs=1e-12)
        assert fraction[-1] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Fraction of the Moon inside the umbra
# ---------------------------------------------------------------------------

class TestUmbralFraction:
    """ECLIPSE_FRAC through ingress, maximum, totality and recovery."""

    def test_partial_eclipse_rises_to_maximum_then_falls(self, catalog):
        """The fraction peaks at greatest eclipse and decreases in recovery."""
        row = event(catalog, "2021 Nov 19")
        before = np.linspace(row["U1"], row["MJD"], 60)
        after = np.linspace(row["MJD"], row["U4"], 60)

        rising = instants(catalog, before)
        falling = instants(catalog, after)

        assert (np.diff(rising) > 0).all()
        assert (np.diff(falling) < 0).all()
        assert rising[-1] == falling[0] == instants(catalog, row["MJD"])[0]
        assert falling[-1] == pytest.approx(0.0, abs=1e-9)

    def test_recovery_mirrors_ingress(self, catalog):
        """The same time before and after greatest eclipse is covered alike."""
        row = event(catalog, "2021 Nov 19")
        offset = np.array([5.0, 30.0, 60.0, 90.0, 100.0]) * MINUTE

        np.testing.assert_allclose(
            instants(catalog, row["MJD"] + offset),
            instants(catalog, row["MJD"] - offset),
            rtol=0, atol=1e-6,
        )

    def test_maximum_of_partial_eclipse_follows_from_its_magnitude(self, catalog):
        """At greatest eclipse the covered area is that of the catalogue geometry."""
        row = event(catalog, "2021 Nov 19")
        distance = abs(row["Gamma"]) / MOON_RADIUS
        r_umbra = distance + 2.0 * row["Mag_Um"] - 1.0

        peak = instants(catalog, row["MJD"])[0]

        # 97.4% of the diameter is immersed, which is 99.1% of the area
        assert peak == pytest.approx(0.9912, abs=5e-4)
        assert peak == pytest.approx(grid_overlap_fraction(distance, r_umbra), abs=2e-3)

    @pytest.mark.parametrize("date", ["2021 Nov 19", "2022 May 16"])
    def test_zero_at_and_outside_umbral_contacts(self, catalog, date):
        """Nothing is covered before first or after last umbral contact."""
        row = event(catalog, date)
        outside = np.array([
            row["P1"], row["U1"] - MINUTE, row["U1"], row["U4"],
            row["U4"] + MINUTE, row["P4"], row["P4"] + 1.0,
        ])
        inside = np.array([row["U1"] + MINUTE, row["U4"] - MINUTE])

        np.testing.assert_allclose(instants(catalog, outside), 0.0, atol=1e-9)
        assert (instants(catalog, inside) > 0).all()
        assert (instants(catalog, inside) < 0.02).all()

    def test_totality_is_fully_covered(self, catalog):
        """The fraction is 1 from second to third contact and below 1 outside."""
        row = event(catalog, "2022 May 16")
        total = np.linspace(row["U2"] + 0.5 * MINUTE, row["U3"] - 0.5 * MINUTE, 50)
        partial = np.array([row["U2"] - 0.5 * MINUTE, row["U3"] + 0.5 * MINUTE])

        np.testing.assert_array_equal(instants(catalog, total), 1.0)
        assert (instants(catalog, partial) < 1.0).all()
        assert (instants(catalog, partial) > 0.99).all()

    @pytest.mark.parametrize("date", ["2022 May 16", "2029 Jun 26"])
    def test_model_reproduces_catalogue_totality(self, catalog, date):
        """Gamma, magnitude and partial duration imply the tabulated totality."""
        row = event(catalog, date)
        seconds = np.arange(row["U1"], row["U4"], SECOND)

        total_minutes = (instants(catalog, seconds) == 1.0).sum() / 60.0

        assert total_minutes == pytest.approx(row["Dur_Total"], abs=0.15)

    def test_penumbral_phases_are_zero(self, catalog):
        """Penumbral phases and penumbral eclipses have no umbral coverage."""
        deep = event(catalog, "2021 Nov 19")
        penumbral = event(catalog, "2023 May 05")
        times = np.concatenate([
            np.linspace(deep["P1"], deep["U1"], 20),
            np.linspace(penumbral["P1"], penumbral["P4"], 20),
        ])

        np.testing.assert_allclose(instants(catalog, times), 0.0, atol=1e-9)

    def test_catalogue_times_are_read_as_utc(self, catalog):
        """An instant 30 s after last contact in UTC is outside the umbra.

        Reading the tabulated Terrestrial Time as UTC would put last contact
        69 s later and leave this instant inside.
        """
        row = event(catalog, "2022 May 16")
        last_contact = utc_mjd("2022-05-16T05:55:08.816")

        just_before, just_after = instants(
            catalog, [last_contact - 30 * SECOND, last_contact + 30 * SECOND]
        )

        assert row["U4"] == pytest.approx(last_contact, abs=1e-3 * SECOND)
        assert just_before > 0
        assert just_after == 0


class TestExposureAveraging:
    """ECLIPSE_FRAC is averaged over the time the shutter is open."""

    @pytest.mark.parametrize("date, start_offset_min, exptime", [
        ("2021 Nov 19", -100.0, 600.0),     # ingress
        ("2021 Nov 19", -10.0, 1400.0),     # straddles greatest eclipse
        ("2021 Nov 19", 95.0, 1360.0),      # crosses last umbral contact
        ("2022 May 16", 30.0, 1640.0),      # crosses third contact
        ("2022 May 16", -120.0, 14400.0),   # contains the whole umbral phase
    ])
    def test_average_equals_mean_of_instantaneous_values(
        self, catalog, date, start_offset_min, exptime
    ):
        """The exposure value is the time average of the instantaneous one."""
        row = event(catalog, date)
        start = row["MJD"] + start_offset_min * MINUTE
        metadata = pd.DataFrame({"MJD": [start], "EXPTIME": [exptime]})

        averaged = compute_eclipse_fraction(metadata, eclipse_df=catalog)[0]

        fine = start + np.linspace(0.0, exptime * SECOND, 20001)
        values = instants(catalog, fine)
        expected = (values[:-1] + values[1:]).mean() / 2.0
        assert averaged == pytest.approx(expected, abs=2e-5)
        assert values.min() <= averaged <= values.max()

    def test_exposure_crossing_last_contact_keeps_its_umbral_part(self, catalog):
        """An exposure that ends in the penumbra averages in the zeros."""
        row = event(catalog, "2021 Nov 19")
        start = row["U4"] - 10 * MINUTE
        metadata = pd.DataFrame({"MJD": [start], "EXPTIME": [1200.0]})

        averaged = compute_eclipse_fraction(metadata, eclipse_df=catalog)[0]
        at_opening, at_midpoint = instants(catalog, [start, start + 600 * SECOND])

        assert at_midpoint == 0
        assert 0 < averaged < at_opening / 2.0

    def test_exposure_touching_a_contact_is_zero(self, catalog):
        """Ending at first contact, or starting at last, gives no coverage."""
        row = event(catalog, "2022 May 16")
        metadata = pd.DataFrame({
            "MJD": [row["U1"] - 600 * SECOND, row["U4"]],
            "EXPTIME": [600.0, 600.0],
        })

        np.testing.assert_allclose(
            compute_eclipse_fraction(metadata, eclipse_df=catalog), 0.0, atol=1e-9
        )

    def test_without_exposure_time_the_value_at_mjd_is_used(self, catalog):
        """MJD-only metadata, and rows with unusable EXPTIME, are instantaneous."""
        row = event(catalog, "2021 Nov 19")
        start = row["MJD"] + 40 * MINUTE
        at_opening = instants(catalog, start)[0]
        timed = pd.DataFrame({
            "MJD": [start] * 5,
            "EXPTIME": [1200.0, np.nan, 0.0, -5.0, 1200.0],
        })

        with_times = compute_eclipse_fraction(timed, eclipse_df=catalog)
        mjd_only = compute_eclipse_fraction(timed[["MJD"]], eclipse_df=catalog)
        disabled = compute_eclipse_fraction(timed, eclipse_df=catalog, exptime_col=None)

        assert with_times[0] == with_times[4] < at_opening
        np.testing.assert_array_equal(with_times[1:4], at_opening)
        np.testing.assert_array_equal(mjd_only, at_opening)
        np.testing.assert_array_equal(disabled, at_opening)

    def test_custom_column_names(self, catalog):
        """The MJD and exposure time columns can be named."""
        row = event(catalog, "2021 Nov 19")
        default = pd.DataFrame({"MJD": [row["MJD"]], "EXPTIME": [900.0]})
        renamed = default.rename(columns={"MJD": "MJD_OBS", "EXPTIME": "OPEN_S"})

        np.testing.assert_array_equal(
            compute_eclipse_fraction(
                renamed, eclipse_df=catalog, mjd_col="MJD_OBS", exptime_col="OPEN_S"
            ),
            compute_eclipse_fraction(default, eclipse_df=catalog),
        )

    def test_rows_keep_their_order_and_inputs_are_untouched(self, catalog):
        """Each row gets its own eclipse's value, in the order given."""
        nov, may = event(catalog, "2021 Nov 19"), event(catalog, "2022 May 16")
        metadata = pd.DataFrame({
            "MJD": [may["MJD"], 59000.0, nov["MJD"], np.nan, may["U1"] + 20 * MINUTE],
            "EXPTIME": [300.0, 900.0, 300.0, 900.0, 300.0],
        }, index=[7, 7, 3, 9, 1])
        metadata_before = metadata.copy(deep=True)
        catalog_before = catalog.copy(deep=True)

        result = compute_eclipse_fraction(metadata, eclipse_df=catalog)

        assert result.shape == (5,)
        assert result[0] == 1.0
        assert result[1] == 0.0
        assert 0.98 < result[2] < 1.0
        assert result[3] == 0.0
        assert 0.0 < result[4] < 0.5
        pd.testing.assert_frame_equal(metadata, metadata_before)
        pd.testing.assert_frame_equal(catalog, catalog_before)


# ---------------------------------------------------------------------------
# Eclipse overlap flag
# ---------------------------------------------------------------------------

class TestEclipseOverlap:
    """Timing overlap with an eclipse is separate from umbral coverage."""

    def test_penumbral_exposures_are_flagged_with_zero_fraction(self, catalog):
        """Exposures in the penumbra overlap the eclipse but are not covered."""
        deep = event(catalog, "2021 Nov 19")
        penumbral = event(catalog, "2023 May 05")
        metadata = pd.DataFrame({
            "MJD": [
                deep["P1"] + 10 * MINUTE,      # penumbral ingress
                deep["MJD"],                   # greatest eclipse
                deep["U4"] + 10 * MINUTE,      # penumbral recovery
                penumbral["MJD"],              # penumbral eclipse
                deep["P4"] + 60 * MINUTE,      # after the eclipse
            ],
            "EXPTIME": [300.0] * 5,
        })

        overlap = compute_eclipse_overlap(metadata, eclipse_df=catalog)
        fraction = compute_eclipse_fraction(metadata, eclipse_df=catalog)

        assert overlap.dtype == bool
        assert overlap.tolist() == [True, True, True, True, False]
        assert (fraction > 0).tolist() == [False, True, False, False, False]

    def test_boundaries(self, catalog):
        """An exposure must share more than an instant with P1 to P4."""
        row = event(catalog, "2022 May 16")
        metadata = pd.DataFrame({
            "MJD": [
                row["P1"] - 600 * SECOND,      # ends exactly at P1
                row["P1"] - 599 * SECOND,      # ends 1 s after P1
                row["P4"] - 1 * SECOND,        # starts 1 s before P4
                row["P4"],                     # starts exactly at P4
            ],
            "EXPTIME": [600.0] * 4,
        })

        overlap = compute_eclipse_overlap(metadata, eclipse_df=catalog)

        assert overlap.tolist() == [False, True, True, False]

    def test_without_exposure_time_the_instant_decides(self, catalog):
        """MJD-only rows are flagged when MJD lies within P1 to P4."""
        row = event(catalog, "2022 May 16")
        metadata = pd.DataFrame({
            "MJD": [row["P1"] - SECOND, row["P1"], row["MJD"], row["P4"],
                    row["P4"] + SECOND, np.nan],
        })

        overlap = compute_eclipse_overlap(metadata, eclipse_df=catalog)

        assert overlap.tolist() == [False, True, True, True, False, False]

    def test_positive_fraction_implies_overlap(self, catalog):
        """Every exposure with umbral coverage is inside an eclipse window."""
        row = event(catalog, "2021 Nov 19")
        metadata = pd.DataFrame({
            "MJD": np.linspace(row["P1"] - 0.05, row["P4"] + 0.05, 300),
            "EXPTIME": 450.0,
        })

        overlap = compute_eclipse_overlap(metadata, eclipse_df=catalog)
        fraction = compute_eclipse_fraction(metadata, eclipse_df=catalog)

        assert overlap[fraction > 0].all()
        assert (overlap & (fraction == 0)).any()
        assert (~overlap).any()


# ---------------------------------------------------------------------------
# Loaders and regeneration
# ---------------------------------------------------------------------------

@pytest.fixture
def offline_catalog(monkeypatch, catalog):
    """Serve the test catalogue wherever the package loads the cached one."""
    monkeypatch.setattr(
        "desisky.data._enrich.load_eclipse_catalog",
        lambda *args, **kwargs: catalog.copy(),
    )
    return catalog


def make_metadata(catalog):
    """Six exposures around the May 2022 eclipse, already enriched otherwise."""
    row = event(catalog, "2022 May 16")
    n = 6
    return pd.DataFrame({
        "NIGHT": 20220515,
        "EXPID": 1000 + np.arange(n),
        "MJD": row["MJD"] + np.array([-200.0, -100.0, -30.0, 0.0, 60.0, 200.0]) * MINUTE,
        "EXPTIME": [600.0, 900.0, 1200.0, 300.0, 1500.0, 600.0],
        "SUNALT": -40.0, "MOONALT": 30.0, "MOONFRAC": 0.99, "MOONSEP": 50.0,
        "SUNSEP": 120.0, "OBSALT": 60.0, "TRANSPARENCY_GFA": 1.0,
        "TILERA": 200.0, "TILEDEC": 20.0,
        "SKY_MAG_V_SPEC": 20.0, "SOLFLUX": 120.0,
        "GALLON": 10.0, "GALLAT": 60.0, "ECLLON": 190.0, "ECLLAT": 25.0,
    })


class TestEclipseFractionInLoaders:
    """Loaders compute the exposure-averaged value and can regenerate it."""

    def test_skyspecvac_averages_over_the_exposure(self, tmp_path, offline_catalog):
        """SkySpecVAC.load() passes EXPTIME through to the calculation."""
        fitsio = pytest.importorskip("fitsio")
        from desisky.data import SkySpecVAC

        metadata = make_metadata(offline_catalog)
        flux = np.ones((len(metadata), 8), dtype=np.float32)
        path = tmp_path / "dr1" / "sky_spectra_vac_v1.fits"
        path.parent.mkdir(parents=True)
        with fitsio.FITS(str(path), "rw", clobber=True) as fits:
            fits.write(np.linspace(3600.0, 9824.0, flux.shape[1]), extname="WAVELENGTH")
            fits.write(flux, extname="FLUX")
            fits.write(np.asarray(metadata.to_records(index=False)), extname="METADATA")

        _, _, loaded = SkySpecVAC(root=tmp_path, download=False).load()

        expected = compute_eclipse_fraction(metadata, eclipse_df=offline_catalog)
        opening = compute_eclipse_fraction(metadata[["MJD"]], eclipse_df=offline_catalog)
        np.testing.assert_array_equal(loaded["ECLIPSE_FRAC"].to_numpy(), expected)
        assert (expected > 0).sum() == 4
        assert not np.array_equal(expected, opening)

    @pytest.mark.parametrize("recompute", [False, True])
    def test_prepare_training_data_recomputes_on_request(
        self, tmp_path, monkeypatch, offline_catalog, recompute
    ):
        """--recompute-eclipse replaces a stored ECLIPSE_FRAC column."""
        if not PREPARE_SCRIPT.exists():
            pytest.skip("scripts/prepare_training_data.py is not available")

        metadata = make_metadata(offline_catalog)
        metadata["ECLIPSE_FRAC"] = 0.5                      # stale stored values
        metadata.to_csv(tmp_path / "meta.csv", index=False)
        np.save(tmp_path / "flux.npy", np.ones((len(metadata), 8), dtype=np.float32))
        out = tmp_path / "out"
        monkeypatch.setattr(sys, "argv", [
            str(PREPARE_SCRIPT),
            "--flux-path", str(tmp_path / "flux.npy"),
            "--meta-path", str(tmp_path / "meta.csv"),
            "--output-dir", str(out),
        ] + (["--recompute-eclipse"] if recompute else []))

        runpy.run_path(str(PREPARE_SCRIPT), run_name="__main__")

        saved = pd.read_csv(out / "metadata_clean.csv")["ECLIPSE_FRAC"].to_numpy()
        if recompute:
            expected = compute_eclipse_fraction(metadata, eclipse_df=offline_catalog)
            np.testing.assert_allclose(saved, expected, rtol=0, atol=1e-12)
            assert saved[0] == saved[-1] == 0.0
            assert saved[3] == 1.0
        else:
            np.testing.assert_array_equal(saved, 0.5)
