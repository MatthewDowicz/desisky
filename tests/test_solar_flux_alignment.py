# SPDX-FileCopyrightText: 2025-present MatthewDowicz <mjdowicz@gmail.com>
#
# SPDX-License-Identifier: MIT

"""
Regression tests for metadata/spectrum row alignment.

``attach_solar_flux`` used to return the metadata sorted by observation time
while the caller's flux array kept its original order, so every row that moved
ended up paired with another exposure's spectrum. These tests pin the row
order, index and values of the enriched metadata, and follow a synthetic
paired metadata/flux dataset through each loader that enriches and filters.

The solar table can list a timestamp more than once. A further set of tests
pins the rule that reduces such timestamps to one value, so that the result
does not depend on the order of the table's rows.

Everything here is synthetic: no network access and no DR1 VAC are needed.
"""

import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from desisky.data import attach_solar_flux, filter_known_contamination

REPO_ROOT = Path(__file__).resolve().parents[1]
PREPARE_SCRIPT = REPO_ROOT / "scripts" / "prepare_training_data.py"

MJD_UNIX_EPOCH = 40587.0  # MJD of 1970-01-01T00:00:00 UTC
N_PIX = 16

# Exclusion window used by the pairing tests. It is patched into the package so
# the tests keep their meaning if the package's own list changes.
TEST_BAD_PERIOD = (20210604, 20210612, "synthetic exclusion window")

# Nights whose solar measurement is withheld, one outside and one inside the
# exclusion window. Every exposure on these nights is beyond the 12 h tolerance.
NIGHTS_WITHOUT_SOLAR = (20210602, 20210608)

REGIME_MASKS = {
    "dark": lambda m: (
        (m["SUNALT"] < -20) & (m["MOONALT"] < -5) & (m["TRANSPARENCY_GFA"] > 0)
    ),
    "moon": lambda m: (
        (m["SUNALT"] < -20) & (m["MOONALT"] > 5) & (m["MOONFRAC"] > 0.5)
        & (m["MOONSEP"] <= 90) & (m["TRANSPARENCY_GFA"] > 0)
    ),
    "twilight": lambda m: (
        (m["SUNALT"] > -20) & (m["MOONALT"] <= -5) & (m["SUNSEP"] <= 110)
        & (m["TRANSPARENCY_GFA"] > 0)
    ),
}


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------

def night_to_mjd(night, hours_utc):
    """MJD of an exposure ``hours_utc`` into the UTC date that ends ``night``."""
    start = pd.Timestamp(str(night)) + pd.Timedelta(days=1, hours=hours_utc)
    return (start - pd.Timestamp("1858-11-17")) / pd.Timedelta(days=1)


def make_solar_table(first_day="2021-05-20", n_days=45, missing_nights=()):
    """One measurement per day at 20:00 UTC, with a value unique to that day.

    Exposures built by :func:`night_to_mjd` between 03:00 and 07:30 UTC are
    7 to 11.5 h after the measurement of their own night and at least 12.5 h
    from any other, so the nearest match is never a tie.
    """
    days = pd.date_range(first_day, periods=n_days, freq="D")
    table = pd.DataFrame({
        "datetime": days + pd.Timedelta(hours=20),
        "fluxobsflux": 70.0 + 0.5 * np.arange(n_days),
    })
    missing = pd.to_datetime([str(night) for night in missing_nights])
    return table[~days.isin(missing)].reset_index(drop=True)


def expected_solflux(mjd, solar, tolerance_hours=12.0,
                     time_col="datetime", flux_col="fluxobsflux"):
    """Brute-force nearest-time lookup, independent of ``pandas.merge_asof``."""
    obs = (np.asarray(mjd, dtype=float) - MJD_UNIX_EPOCH) * 86400.0
    sol = solar[time_col].to_numpy().astype("datetime64[s]").astype(float)
    separation = np.abs(obs[:, None] - sol[None, :])
    values = solar[flux_col].to_numpy(dtype=float)[separation.argmin(axis=1)]
    values[separation.min(axis=1) > tolerance_hours * 3600.0] = np.nan
    return values


def make_observations(n_nights=6):
    """A small chronological metadata table with mixed column types."""
    nights = np.repeat(np.arange(20210601, 20210601 + n_nights), 4)
    hours = np.tile([3.0, 4.5, 6.0, 7.5], n_nights)
    n = len(nights)
    return pd.DataFrame({
        "EXPID": 1000 + np.arange(n),
        "MJD": [night_to_mjd(night, hour) for night, hour in zip(nights, hours)],
        "NIGHT": nights,
        "AIRMASS": np.linspace(1.0, 2.0, n).astype(np.float32),
        "PROGRAM": [f"prog-{i}" for i in range(n)],
    })


def spectra_for(expids, n_pix=N_PIX):
    """Spectra that identify their own exposure.

    Pixel 0 holds the EXPID and the other pixels are a pattern seeded by it,
    so a spectrum can be traced to its exposure without consulting metadata.
    """
    flux = np.empty((len(expids), n_pix), dtype=np.float32)
    for i, expid in enumerate(np.asarray(expids)):
        flux[i] = np.random.default_rng(int(expid)).uniform(0.5, 2.0, n_pix)
        flux[i, 0] = expid
    return flux


def spectrum_expids(flux):
    """Recover each spectrum's exposure from the spectrum alone."""
    return np.rint(flux[:, 0]).astype(np.int64)


def assert_paired(metadata, flux):
    """Every metadata row must sit next to the spectrum of its own exposure."""
    assert len(metadata) == len(flux)
    expids = metadata["EXPID"].to_numpy()
    np.testing.assert_array_equal(spectrum_expids(flux), expids)
    np.testing.assert_array_equal(flux, spectra_for(expids, flux.shape[1]))


def make_paired_dataset(seed=20261218):
    """Paired (metadata, flux) for 15 nights x 4 exposures, in shuffled order.

    The four exposures of a night are dark, moon, twilight and dark. Three
    rows have zero transparency. EXPID is unrelated to time order.
    """
    nights = np.repeat(np.arange(20210601, 20210616), 4)
    slot = np.tile(np.arange(4), 15)
    hours = np.array([3.0, 4.5, 6.0, 7.5])[slot]
    n = len(nights)
    rng = np.random.default_rng(seed)

    meta = pd.DataFrame({
        "NIGHT": nights,
        "EXPID": 90000 + 7 * rng.permutation(n),
        "MJD": [night_to_mjd(night, hour) for night, hour in zip(nights, hours)],
        "SUNALT": np.where(slot == 2, -15.0, -30.0),
        "MOONALT": np.where(slot == 1, 40.0, -20.0),
        "MOONFRAC": np.where(slot == 1, 0.8, 0.2),
        "MOONSEP": 60.0 + slot,
        "SUNSEP": 90.0 + slot,
        "OBSALT": rng.uniform(40.0, 85.0, n),
        "TRANSPARENCY_GFA": rng.uniform(0.7, 1.1, n),
        "TILERA": rng.uniform(0.0, 360.0, n),
        "TILEDEC": rng.uniform(-20.0, 80.0, n),
        "ECLIPSE_FRAC": 0.0,
    })
    meta["SKY_MAG_V_SPEC"] = 21.0 + (meta["EXPID"] % 97) / 100.0
    meta["PROGRAM"] = "prog-" + meta["EXPID"].astype(str)
    meta.loc[[5, 22, 41], "TRANSPARENCY_GFA"] = 0.0

    meta = meta.iloc[rng.permutation(n)].reset_index(drop=True)
    assert not meta["MJD"].is_monotonic_increasing
    return meta, spectra_for(meta["EXPID"])


def in_bad_period(night):
    start, end, _ = TEST_BAD_PERIOD
    return (night >= start) & (night <= end)


@pytest.fixture
def solar():
    """Complete synthetic solar table (every night has a match)."""
    return make_solar_table()


@pytest.fixture
def offline_solar(monkeypatch):
    """Serve a synthetic solar table wherever the package loads the cached one."""
    table = make_solar_table(missing_nights=NIGHTS_WITHOUT_SOLAR)
    monkeypatch.setattr(
        "desisky.data._enrich.load_solar_flux",
        lambda *args, **kwargs: table.copy(),
    )
    return table


@pytest.fixture
def bad_period(monkeypatch):
    """Pin the quality exclusion to ``TEST_BAD_PERIOD``."""
    monkeypatch.setattr(
        "desisky.data._quality.KNOWN_BAD_PERIODS", [TEST_BAD_PERIOD]
    )


# ---------------------------------------------------------------------------
# attach_solar_flux
# ---------------------------------------------------------------------------

def assert_rows_untouched(result, metadata, solar, mjd_col="MJD", **oracle):
    """``result`` must be ``metadata`` row for row, plus a correct SOLFLUX."""
    original = [c for c in metadata.columns if c != "SOLFLUX"]
    added = [] if "SOLFLUX" in metadata.columns else ["SOLFLUX"]

    assert list(result.columns) == list(metadata.columns) + added
    pd.testing.assert_index_equal(result.index, metadata.index)
    pd.testing.assert_frame_equal(result[original], metadata[original])
    np.testing.assert_array_equal(
        result["SOLFLUX"].to_numpy(dtype=float),
        expected_solflux(metadata[mjd_col], solar, **oracle),
    )


class TestAttachSolarFluxRowOrder:
    """attach_solar_flux returns the rows it was given, in the order given."""

    @pytest.mark.parametrize("order", ["chronological", "shuffled", "reversed"])
    def test_row_order_is_preserved(self, solar, order):
        """Output rows follow the input order whatever the time order is."""
        metadata = make_observations()
        if order == "shuffled":
            perm = np.random.default_rng(3).permutation(len(metadata))
            metadata = metadata.iloc[perm].reset_index(drop=True)
        elif order == "reversed":
            metadata = metadata.iloc[::-1].reset_index(drop=True)

        result = attach_solar_flux(metadata, solar, verbose=False)

        assert result["EXPID"].tolist() == metadata["EXPID"].tolist()
        assert_rows_untouched(result, metadata, solar)
        assert result["SOLFLUX"].notna().all()

    def test_duplicate_observation_mjds(self, solar):
        """Rows sharing an MJD stay where they were and get the same value."""
        metadata = make_observations()
        metadata.loc[[1, 9, 17], "MJD"] = metadata.loc[20, "MJD"]
        metadata.loc[[2, 3], "MJD"] = metadata.loc[12, "MJD"]
        perm = np.random.default_rng(5).permutation(len(metadata))
        metadata = metadata.iloc[perm].reset_index(drop=True)

        result = attach_solar_flux(metadata, solar, verbose=False)

        assert_rows_untouched(result, metadata, solar)
        assert (result.groupby("MJD")["SOLFLUX"].nunique() == 1).all()

    def test_nonconsecutive_index_is_preserved(self, solar):
        """A filtered, unordered integer index comes back unchanged."""
        metadata = make_observations()
        perm = np.random.default_rng(7).permutation(len(metadata))
        metadata = metadata.iloc[perm]
        metadata.index = pd.Index(perm * 13 + 100, name="source_row")

        result = attach_solar_flux(metadata, solar, verbose=False)

        assert result.index.tolist() == metadata.index.tolist()
        assert_rows_untouched(result, metadata, solar)

    def test_nonconsecutive_index_on_chronological_input(self, solar):
        """The index survives even when no row has to move."""
        metadata = make_observations().iloc[::3]
        assert metadata.index.tolist() != list(range(len(metadata)))

        result = attach_solar_flux(metadata, solar, verbose=False)

        assert_rows_untouched(result, metadata, solar)

    def test_duplicate_index_labels_are_preserved(self, solar):
        """Repeated index labels do not disturb the row order or the values."""
        metadata = make_observations()
        perm = np.random.default_rng(11).permutation(len(metadata))
        metadata = metadata.iloc[perm]
        metadata.index = pd.Index(
            ["a", "b", "a", "c"] * (len(metadata) // 4), name="tag"
        )

        result = attach_solar_flux(metadata, solar, verbose=False)

        assert result.index.tolist() == metadata.index.tolist()
        assert_rows_untouched(result, metadata, solar)

    def test_existing_solflux_is_replaced_in_place(self, solar):
        """A stale SOLFLUX column is overwritten without moving any column."""
        metadata = make_observations().iloc[::-1].reset_index(drop=True)
        metadata.insert(2, "SOLFLUX", -1.0)

        result = attach_solar_flux(metadata, solar, verbose=False)

        assert list(result.columns) == list(metadata.columns)
        assert_rows_untouched(result, metadata, solar)
        assert (result["SOLFLUX"] > 0).all()

    def test_unmatched_rows_get_nan_at_their_own_position(self):
        """Rows outside the tolerance are NaN; their neighbours are not."""
        solar = make_solar_table(missing_nights=(20210602, 20210605))
        metadata = make_observations()
        perm = np.random.default_rng(13).permutation(len(metadata))
        metadata = metadata.iloc[perm].reset_index(drop=True)

        result = attach_solar_flux(metadata, solar, verbose=False)

        unmatched = metadata["NIGHT"].isin([20210602, 20210605])
        assert unmatched.sum() == 8
        assert result["SOLFLUX"].isna().tolist() == unmatched.tolist()
        assert_rows_untouched(result, metadata, solar)

    def test_default_tolerance_is_twelve_hours(self):
        """Matches are kept up to 12 h on either side and dropped beyond."""
        solar = pd.DataFrame({
            "datetime": pd.to_datetime(["2021-06-01 20:00"]),
            "fluxobsflux": [80.0],
        })
        reference = night_to_mjd(20210531, 20.0)
        offsets_h = np.array([13.0, -11.0, 11.0, -13.0, 0.0])
        metadata = pd.DataFrame({"MJD": reference + offsets_h / 24.0})

        result = attach_solar_flux(metadata, solar, verbose=False)

        np.testing.assert_array_equal(
            result["SOLFLUX"].to_numpy(), [np.nan, 80.0, 80.0, np.nan, 80.0]
        )

    def test_custom_tolerance(self, solar):
        """A narrower tolerance leaves the later exposures unmatched."""
        metadata = make_observations().iloc[::-1].reset_index(drop=True)

        result = attach_solar_flux(
            metadata, solar, time_tolerance="9h", verbose=False
        )

        assert result["SOLFLUX"].isna().sum() == len(metadata) // 2
        assert_rows_untouched(result, metadata, solar, tolerance_hours=9.0)

    def test_custom_column_names(self, solar):
        """Custom names work and leave no solar-table column behind."""
        metadata = make_observations().rename(columns={"MJD": "MJD_OBS"})
        metadata = metadata.iloc[::-1].reset_index(drop=True)
        custom_solar = solar.rename(
            columns={"datetime": "obs_time", "fluxobsflux": "f107"}
        )

        result = attach_solar_flux(
            metadata, custom_solar,
            mjd_col="MJD_OBS", solar_time_col="obs_time",
            solar_flux_col="f107", verbose=False,
        )

        assert list(result.columns) == list(metadata.columns) + ["SOLFLUX"]
        assert_rows_untouched(
            result, metadata, custom_solar, mjd_col="MJD_OBS",
            time_col="obs_time", flux_col="f107",
        )

    def test_metadata_columns_named_like_solar_ones_survive(self, solar):
        """Metadata columns sharing a name with a solar column are kept."""
        metadata = make_observations().iloc[::-1].reset_index(drop=True)
        metadata["datetime"] = [f"note-{i}" for i in range(len(metadata))]
        metadata["fluxobsflux"] = np.arange(len(metadata), dtype=float)

        result = attach_solar_flux(metadata, solar, verbose=False)

        assert_rows_untouched(result, metadata, solar)

    def test_all_metadata_values_and_dtypes_are_preserved(self, solar):
        """Every original cell and dtype is identical after enrichment."""
        metadata = make_observations()
        n = len(metadata)
        metadata["FLAG"] = np.arange(n) % 3 == 0
        metadata["SEEING"] = np.where(np.arange(n) % 5 == 0, np.nan, 1.1)
        metadata["TILEID"] = np.arange(n, dtype=np.int32) * 11
        metadata["STAMP"] = pd.date_range("2021-06-01", periods=n, freq="h")
        perm = np.random.default_rng(17).permutation(n)
        metadata = metadata.iloc[perm].reset_index(drop=True)

        result = attach_solar_flux(metadata, solar, verbose=False)

        assert_rows_untouched(result, metadata, solar)
        assert result.dtypes.drop("SOLFLUX").equals(metadata.dtypes)

    def test_inputs_are_not_mutated(self):
        """Neither input changes, even when both need sorting internally."""
        solar = make_solar_table().iloc[::-1].reset_index(drop=True)
        solar.loc[3, "fluxobsflux"] = np.nan
        metadata = make_observations().iloc[::-1]
        metadata_before = metadata.copy(deep=True)
        solar_before = solar.copy(deep=True)

        result = attach_solar_flux(metadata, solar, verbose=False)

        assert result is not metadata
        pd.testing.assert_frame_equal(metadata, metadata_before)
        pd.testing.assert_frame_equal(solar, solar_before)
        assert_rows_untouched(result, metadata, solar.dropna())

    def test_repeated_enrichment_is_stable(self, solar):
        """Enriching again, or enriching the result, changes nothing."""
        metadata = make_observations()
        perm = np.random.default_rng(19).permutation(len(metadata))
        metadata = metadata.iloc[perm].reset_index(drop=True)

        first = attach_solar_flux(metadata, solar, verbose=False)
        second = attach_solar_flux(metadata, solar, verbose=False)
        chained = attach_solar_flux(first, solar, verbose=False)

        pd.testing.assert_frame_equal(first, second)
        pd.testing.assert_frame_equal(first, chained)
        assert chained["EXPID"].tolist() == metadata["EXPID"].tolist()

    def test_expid_column_is_not_required(self, solar):
        """Only the MJD column is needed."""
        metadata = make_observations()[["MJD"]].iloc[::-1]

        result = attach_solar_flux(metadata, solar, verbose=False)

        assert list(result.columns) == ["MJD", "SOLFLUX"]
        assert_rows_untouched(result, metadata, solar)


# ---------------------------------------------------------------------------
# Duplicate solar timestamps
# ---------------------------------------------------------------------------

def make_duplicated_solar_table():
    """A daily table with repeated timestamps, and the table it should reduce to.

    Day 12 is the measurement matched by night 20210601, day 13 by 20210602,
    and so on (see :func:`make_solar_table`).

    * day 12: the same value three times
    * day 13: two different values
    * day 14: three different values
    * day 15: one value twice and a different value once
    """
    base = make_solar_table()
    time, flux = base["datetime"], base["fluxobsflux"]
    extra = pd.DataFrame({
        "datetime": [time[12], time[12], time[13], time[14], time[14],
                     time[15], time[15]],
        "fluxobsflux": [flux[12], flux[12], flux[13] + 2.0, flux[14] + 1.0,
                        flux[14] + 5.0, flux[15], flux[15] + 2.0],
    })
    duplicated = pd.concat([base, extra], ignore_index=True)

    resolved = base.copy()
    resolved.loc[13, "fluxobsflux"] += 1.0   # mean of v and v + 2
    resolved.loc[14, "fluxobsflux"] += 1.0   # median of v, v + 1, v + 5
    resolved.loc[15, "fluxobsflux"] += 1.0   # median of the distinct v and v + 2
    return duplicated, resolved


class TestDuplicateSolarTimestamps:
    """A timestamp listed more than once yields one value, in any row order."""

    @pytest.mark.parametrize("order", ["original", "reversed", "shuffled-1",
                                       "shuffled-2", "sorted-by-value"])
    def test_result_does_not_depend_on_table_order(self, order):
        """Original, reversed and shuffled solar tables give the same SOLFLUX."""
        duplicated, resolved = make_duplicated_solar_table()
        if order == "reversed":
            duplicated = duplicated.iloc[::-1]
        elif order.startswith("shuffled"):
            seed = int(order[-1])
            perm = np.random.default_rng(seed).permutation(len(duplicated))
            duplicated = duplicated.iloc[perm]
        elif order == "sorted-by-value":
            duplicated = duplicated.sort_values("fluxobsflux", ascending=False)
        metadata = make_observations().iloc[::-1].reset_index(drop=True)

        result = attach_solar_flux(metadata, duplicated, verbose=False)

        assert_rows_untouched(result, metadata, resolved)
        assert result["SOLFLUX"].notna().all()

    def test_identical_duplicates_count_once(self, solar):
        """Repeating a row of the solar table changes nothing."""
        metadata = make_observations()
        repeated = pd.concat([solar, solar.iloc[10:20], solar.iloc[12:14]])

        result = attach_solar_flux(metadata, repeated, verbose=False)

        pd.testing.assert_frame_equal(
            result, attach_solar_flux(metadata, solar, verbose=False)
        )

    def test_conflicting_values_use_median_of_distinct_values(self):
        """Two values give their mean; a repeated value is not counted twice."""
        when = pd.to_datetime(["2021-06-01 20:00"] * 3 + ["2021-06-02 20:00"] * 3)
        solar = pd.DataFrame({
            "datetime": when,
            "fluxobsflux": [70.0, 70.0, 72.0, 80.0, 81.0, 90.0],
        })
        metadata = pd.DataFrame({
            "MJD": [night_to_mjd(20210601, 3.0), night_to_mjd(20210602, 3.0)],
        })

        result = attach_solar_flux(metadata, solar, verbose=False)

        assert result["SOLFLUX"].tolist() == [71.0, 81.0]

    def test_priority_column_selects_authoritative_measurement(self):
        """With a priority column, the highest-ranked measurements decide."""
        when = pd.to_datetime(
            ["2021-06-01 20:00"] * 3 + ["2021-06-02 20:00"] * 3
            + ["2021-06-03 20:00"] * 2
        )
        solar = pd.DataFrame({
            "datetime": when,
            "fluxobsflux": [70.0, 72.0, 90.0, 80.0, 84.0, 99.0, 60.0, 64.0],
            "rank": [1, 1, 2, 3, 3, np.nan, 1, 1],
        })
        metadata = pd.DataFrame({"MJD": [
            night_to_mjd(20210601, 3.0),   # one top-ranked value: 90
            night_to_mjd(20210602, 3.0),   # two top-ranked values: mean 82
            night_to_mjd(20210603, 3.0),   # equal ranks: mean 62
        ]})

        ranked = attach_solar_flux(
            metadata, solar, solar_priority_col="rank", verbose=False
        )
        unranked = attach_solar_flux(metadata, solar, verbose=False)
        reordered = attach_solar_flux(
            metadata, solar.iloc[::-1], solar_priority_col="rank", verbose=False
        )

        assert ranked["SOLFLUX"].tolist() == [90.0, 82.0, 62.0]
        assert unranked["SOLFLUX"].tolist() == [72.0, 84.0, 62.0]
        pd.testing.assert_frame_equal(ranked, reordered)
        assert list(ranked.columns) == ["MJD", "SOLFLUX"]

    def test_non_finite_values_are_ignored_at_conflicts(self):
        """Infinite and missing values do not enter the median."""
        when = pd.to_datetime(["2021-06-01 20:00"] * 4 + ["2021-06-02 20:00"] * 2)
        solar = pd.DataFrame({
            "datetime": when,
            "fluxobsflux": [70.0, np.inf, 72.0, np.nan, np.nan, 80.0],
        })
        metadata = pd.DataFrame({
            "MJD": [night_to_mjd(20210601, 3.0), night_to_mjd(20210602, 3.0)],
        })

        result = attach_solar_flux(metadata, solar, verbose=False)

        assert result["SOLFLUX"].tolist() == [71.0, 80.0]

    def test_solar_table_with_duplicates_is_not_modified(self):
        """Resolving duplicates works on a copy of the caller's table."""
        duplicated, resolved = make_duplicated_solar_table()
        duplicated = duplicated.iloc[::-1]
        before = duplicated.copy(deep=True)
        metadata = make_observations()

        result = attach_solar_flux(metadata, duplicated, verbose=False)

        pd.testing.assert_frame_equal(duplicated, before)
        assert_rows_untouched(result, metadata, resolved)

    def test_integer_values_stay_integer_without_conflicts(self, solar):
        """A table of whole numbers with no conflict keeps its dtype."""
        whole = solar.assign(fluxobsflux=np.arange(100, 100 + len(solar)))
        metadata = make_observations()

        result = attach_solar_flux(metadata, whole, verbose=False)

        assert result["SOLFLUX"].dtype.kind == "i"
        assert_rows_untouched(result, metadata, whole)


# ---------------------------------------------------------------------------
# Paired metadata and spectra through enrichment and filtering
# ---------------------------------------------------------------------------

def write_vac_fits(path, metadata, flux):
    """Write a FITS file with the layout ``load_skyspec_vac`` reads."""
    import fitsio

    path.parent.mkdir(parents=True, exist_ok=True)
    table = metadata.drop(columns="PROGRAM").to_records(index=False)
    wavelength = np.linspace(3600.0, 9824.0, flux.shape[1])
    with fitsio.FITS(str(path), "rw", clobber=True) as fits:
        fits.write(wavelength, extname="WAVELENGTH")
        fits.write(flux, extname="FLUX")
        fits.write(np.asarray(table), extname="METADATA")


class TestMetadataSpectrumPairing:
    """A spectrum stays with its own metadata row through every loader."""

    def test_enrichment_and_filtering_keep_pairs(self, offline_solar, bad_period):
        """Pairs survive enrichment, the quality filter and both masks."""
        pytest.importorskip("astropy")
        from desisky.data import add_ecliptic_coordinates, add_galactic_coordinates

        raw, flux = make_paired_dataset()
        assert_paired(raw, flux)

        metadata = attach_solar_flux(raw, verbose=False)
        metadata = add_galactic_coordinates(metadata)
        metadata = add_ecliptic_coordinates(metadata)
        assert_paired(metadata, flux)
        pd.testing.assert_frame_equal(metadata[raw.columns], raw)

        kept_meta, kept_flux, n_removed = filter_known_contamination(
            metadata, flux, verbose=False
        )
        bad = in_bad_period(raw["NIGHT"]).to_numpy()
        assert n_removed == bad.sum() == 36
        assert_paired(kept_meta, kept_flux)
        # The exposures dropped from the metadata are the spectra dropped.
        removed_expids = set(raw["EXPID"]) - set(kept_meta["EXPID"])
        removed_spectra = set(spectrum_expids(flux)) - set(spectrum_expids(kept_flux))
        assert removed_expids == removed_spectra == set(raw.loc[bad, "EXPID"])

        for regime, select in REGIME_MASKS.items():
            mask = select(kept_meta).to_numpy()
            assert mask.any(), regime
            assert_paired(kept_meta[mask], kept_flux[mask])

        finite = np.isfinite(kept_meta["SOLFLUX"].to_numpy())
        assert 0 < finite.sum() < len(finite)
        assert_paired(kept_meta[finite], kept_flux[finite])
        assert not kept_meta.loc[finite, "NIGHT"].isin(NIGHTS_WITHOUT_SOLAR).any()

    @pytest.mark.parametrize("exclude_known_bad", [False, True])
    def test_skyspecvac_load_keeps_pairs(
        self, tmp_path, offline_solar, bad_period, exclude_known_bad
    ):
        """SkySpecVAC.load() returns each spectrum with its own metadata."""
        pytest.importorskip("fitsio")
        pytest.importorskip("astropy")
        from desisky.data import SkySpecVAC

        raw, raw_flux = make_paired_dataset()
        write_vac_fits(tmp_path / "dr1" / "sky_spectra_vac_v1.fits", raw, raw_flux)

        vac = SkySpecVAC(
            root=tmp_path, download=False, exclude_known_bad=exclude_known_bad
        )
        _, flux, metadata = vac.load()

        keep = ~in_bad_period(raw["NIGHT"]) if exclude_known_bad else raw["NIGHT"] > 0
        assert len(metadata) == (24 if exclude_known_bad else 60)
        assert metadata["EXPID"].tolist() == raw.loc[keep, "EXPID"].tolist()
        assert_paired(metadata, flux)

        numeric = raw.columns.drop("PROGRAM")  # text column is not written to FITS
        pd.testing.assert_frame_equal(
            metadata[numeric], raw.loc[keep, numeric].reset_index(drop=True)
        )
        np.testing.assert_array_equal(
            metadata["SOLFLUX"].to_numpy(),
            expected_solflux(metadata["MJD"], offline_solar),
        )

    @pytest.mark.parametrize("regime, loader", [
        ("dark", "load_dark_time"),
        ("moon", "load_moon_contaminated"),
        ("twilight", "load_sun_contaminated"),
    ])
    def test_skyspecvac_subsets_keep_pairs(
        self, tmp_path, offline_solar, bad_period, regime, loader
    ):
        """Each regime subset holds the expected exposures and their spectra."""
        pytest.importorskip("fitsio")
        pytest.importorskip("astropy")
        from desisky.data import SkySpecVAC

        raw, raw_flux = make_paired_dataset()
        write_vac_fits(tmp_path / "dr1" / "sky_spectra_vac_v1.fits", raw, raw_flux)

        vac = SkySpecVAC(root=tmp_path, download=False, exclude_known_bad=True)
        _, flux, metadata = getattr(vac, loader)()

        expected = raw[~in_bad_period(raw["NIGHT"]) & REGIME_MASKS[regime](raw)]
        assert len(expected) > 0
        assert metadata["EXPID"].tolist() == expected["EXPID"].tolist()
        assert_paired(metadata, flux)

    @pytest.mark.parametrize("flags", [[], ["--no-quality-filter"]])
    def test_prepare_training_data_keeps_pairs(
        self, tmp_path, monkeypatch, offline_solar, bad_period, flags
    ):
        """scripts/prepare_training_data.py writes paired metadata and flux."""
        pytest.importorskip("astropy")
        if not PREPARE_SCRIPT.exists():
            pytest.skip("scripts/prepare_training_data.py is not available")

        raw, raw_flux = make_paired_dataset()
        raw.to_csv(tmp_path / "meta.csv", index=False)
        np.save(tmp_path / "flux.npy", raw_flux)
        out = tmp_path / "out"
        monkeypatch.setattr(sys, "argv", [
            str(PREPARE_SCRIPT),
            "--flux-path", str(tmp_path / "flux.npy"),
            "--meta-path", str(tmp_path / "meta.csv"),
            "--output-dir", str(out),
            *flags,
        ])

        runpy.run_path(str(PREPARE_SCRIPT), run_name="__main__")

        metadata = pd.read_csv(out / "metadata_clean.csv")
        flux = np.load(out / "flux_clean.npy")
        keep = raw["TRANSPARENCY_GFA"] > 0
        if not flags:
            keep &= ~in_bad_period(raw["NIGHT"])

        assert metadata["EXPID"].tolist() == raw.loc[keep, "EXPID"].tolist()
        assert metadata["PROGRAM"].tolist() == raw.loc[keep, "PROGRAM"].tolist()
        assert_paired(metadata, flux)
        np.testing.assert_array_equal(np.load(out / "flux_clean.npz")["flux"], flux)
        np.testing.assert_array_equal(
            metadata["SOLFLUX"].to_numpy(),
            expected_solflux(metadata["MJD"], offline_solar),
        )

        moon = pd.read_csv(out / "metadata_moon.csv")
        expected_moon = raw[keep & REGIME_MASKS["moon"](raw)]
        assert moon["EXPID"].tolist() == expected_moon["EXPID"].tolist()

    def test_ldm_finite_mask_covers_metadata(self):
        """Rows with non-finite conditioning leave all three arrays together."""
        from desisky.scripts.train_ldm import _drop_nonfinite_rows

        raw, flux = make_paired_dataset()
        conditioning = raw[["OBSALT", "TRANSPARENCY_GFA"]].to_numpy(
            dtype=np.float32, copy=True
        )
        conditioning[[2, 30], 0] = np.nan
        conditioning[45, 1] = np.inf
        metadata = raw.set_index(pd.Index(np.arange(len(raw)) * 3 + 5))

        out_flux, out_cond, out_meta = _drop_nonfinite_rows(
            flux, conditioning, metadata
        )

        keep = np.ones(len(raw), dtype=bool)
        keep[[2, 30, 45]] = False
        assert len(out_flux) == len(out_cond) == len(out_meta) == 57
        assert out_meta.index.tolist() == list(range(57))
        assert out_meta["EXPID"].tolist() == raw.loc[keep, "EXPID"].tolist()
        assert_paired(out_meta, out_flux)
        np.testing.assert_array_equal(out_cond, conditioning[keep])

    def test_ldm_finite_mask_without_bad_rows(self):
        """Nothing is dropped or reordered when all conditioning is finite."""
        from desisky.scripts.train_ldm import _drop_nonfinite_rows

        raw, flux = make_paired_dataset()
        conditioning = raw[["OBSALT", "TRANSPARENCY_GFA"]].to_numpy(np.float32)

        out_flux, out_cond, out_meta = _drop_nonfinite_rows(flux, conditioning, raw)

        np.testing.assert_array_equal(out_flux, flux)
        np.testing.assert_array_equal(out_cond, conditioning)
        pd.testing.assert_frame_equal(out_meta, raw)

    @pytest.mark.parametrize("variant", ["dark", "moon", "twilight"])
    def test_ldm_tabular_preparation_keeps_pairs(
        self, offline_solar, bad_period, variant
    ):
        """The CSV/FITS steps of desisky-train-ldm keep all three arrays paired.

        Follows the order used by the CLI: regime mask, quality filter,
        enrichment, conditioning extraction, finite mask.
        """
        pytest.importorskip("astropy")
        from desisky.data import add_ecliptic_coordinates, add_galactic_coordinates
        from desisky.scripts.train_ldm import CONDITIONING_COLS, _drop_nonfinite_rows

        raw, flux = make_paired_dataset()
        cond_cols = CONDITIONING_COLS[variant]

        mask = REGIME_MASKS[variant](raw)
        flux = flux[mask]
        metadata = raw[mask].reset_index(drop=True)
        metadata, flux, _ = filter_known_contamination(metadata, flux, verbose=False)
        metadata = attach_solar_flux(metadata, time_tolerance="12h", verbose=False)
        metadata = add_galactic_coordinates(metadata)
        metadata = add_ecliptic_coordinates(metadata)
        conditioning = metadata[cond_cols].to_numpy().astype(np.float32)
        flux, conditioning, metadata = _drop_nonfinite_rows(
            flux, conditioning, metadata
        )

        expected = raw[mask & ~in_bad_period(raw["NIGHT"])]
        if "SOLFLUX" in cond_cols:
            expected = expected[~expected["NIGHT"].isin(NIGHTS_WITHOUT_SOLAR)]
        assert len(expected) > 0
        assert metadata["EXPID"].tolist() == expected["EXPID"].tolist()
        assert_paired(metadata, flux)

        # OBSALT is unique per exposure: check it against each spectrum's EXPID.
        by_expid = raw.set_index("EXPID")
        np.testing.assert_array_equal(
            conditioning[:, cond_cols.index("OBSALT")],
            by_expid.loc[spectrum_expids(flux), "OBSALT"].to_numpy(np.float32),
        )
        np.testing.assert_array_equal(
            conditioning, metadata[cond_cols].to_numpy().astype(np.float32)
        )
        assert np.isfinite(conditioning).all()
