# SPDX-FileCopyrightText: 2025-present MatthewDowicz <mjdowicz@gmail.com>
#
# SPDX-License-Identifier: MIT

"""
Data enrichment utilities for adding computed columns to DESI Sky Spectra VAC.

This module provides functions to compute V-band magnitudes from spectra and
ECLIPSE_FRAC (umbral eclipse coverage fraction) for observations.
"""

from __future__ import annotations
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

from ._core import default_root, ensure_dir, download_file


# Eclipse catalog specification
ECLIPSE_CATALOG_URL = "https://eclipse.gsfc.nasa.gov/5MCLE/5MKLEcatalog.txt"
ECLIPSE_CATALOG_FILENAME = "5MKLEcatalog.txt"
ECLIPSE_CATALOG_SUBDIR = "eclipse"

# Lunar radius in Earth equatorial radii (the IAU value used by the catalogue)
_MOON_RADIUS_EARTH_RADII = 0.2725076
# Trapezoid intervals used to average the umbral fraction over an exposure
_EXPOSURE_AVERAGE_STEPS = 512
_MIN_PER_DAY = 1440.0
_SEC_PER_DAY = 86400.0


def compute_vband_magnitudes(flux: np.ndarray, wavelength: np.ndarray) -> np.ndarray:
    """
    Compute V-band AB magnitudes from sky spectra using speclite.

    Parameters
    ----------
    flux : np.ndarray
        2D array of flux values. Shape: (n_spectra, n_wavelengths)
        Units: assumed to be in 1e-17 erg/s/cm^2/Angstrom (DESI VAC units)
    wavelength : np.ndarray
        1D array of wavelengths in Angstroms. Shape: (n_wavelengths,)

    Returns
    -------
    vband_mags : np.ndarray
        1D array of V-band AB magnitudes. Shape: (n_spectra,)

    Raises
    ------
    ImportError
        If speclite is not installed.
    """
    try:
        from speclite.filters import load_filters
    except ImportError as e:
        raise ImportError(
            "speclite is required for V-band calculation. "
            "Install with: pip install speclite"
        ) from e

    vband_filter = load_filters('bessell-V')
    vband_mags = np.array([
        vband_filter.get_ab_magnitudes(flux[i] * 1e-17, wavelength)['bessell-V'].item()
        for i in range(flux.shape[0])
    ])

    return vband_mags


def load_eclipse_catalog(
    catalog_path: str | Path | None = None,
    download: bool = True,
    root: str | Path | None = None,
) -> "pd.DataFrame":
    """
    Load the Five Millennium Canon of Lunar Eclipses catalog.

    If the catalog is not found locally and download=True, it will be
    downloaded from NASA's eclipse website.

    Parameters
    ----------
    catalog_path : str | Path | None
        Path to the eclipse catalog file. If None, uses the default location
        in the desisky data directory (~/.desisky/data/eclipse/).
    download : bool, default True
        If True, download the catalog if it doesn't exist locally.
    root : str | Path | None
        Root data directory. If None, uses default_root() from _core.

    Returns
    -------
    eclipse_df : pd.DataFrame
        One row per eclipse, with the catalogue columns and:

        - ``MJD``: greatest eclipse as a UTC MJD, the time scale of DESI
          exposure MJDs
        - ``MJD_TT``: greatest eclipse in Terrestrial Time, as tabulated
        - ``P1``, ``U1``, ``U2``, ``U3``, ``U4``, ``P4``: contact times as
          UTC MJDs, placed symmetrically about greatest eclipse using the
          catalogue durations. Contacts an eclipse does not have are NaN.

    Raises
    ------
    ImportError
        If pandas or astropy is not installed.
    FileNotFoundError
        If the catalog file cannot be found and download=False.
    """
    try:
        import warnings

        import pandas as pd
        from astropy.time import Time
        from erfa import ErfaWarning
    except ImportError as e:
        raise ImportError(
            "pandas and astropy are required for eclipse calculations. "
            "Install with: pip install pandas astropy"
        ) from e

    # Determine catalog path
    if catalog_path is None:
        base = Path(root) if root is not None else default_root()
        catalog_dir = ensure_dir(base / ECLIPSE_CATALOG_SUBDIR)
        catalog_path = catalog_dir / ECLIPSE_CATALOG_FILENAME
    else:
        catalog_path = Path(catalog_path)

    # Download if missing
    if not catalog_path.exists():
        if download:
            download_file(ECLIPSE_CATALOG_URL, catalog_path, expected_sha256=None, force=False)
        else:
            raise FileNotFoundError(
                f"Eclipse catalog not found at {catalog_path}. Set download=True to download."
            )

    # Column specifications
    colspecs = [
        (0, 5), (6, 19), (21, 29), (37, 43), (44, 48), (51, 54), (55, 57),
        (59, 66), (68, 74), (75, 82), (84, 89), (91, 96), (98, 103), (106, 109), (111, 115)
    ]
    column_names = [
        'Cat_Num', 'Calendar_Date', 'TD_of_Greatest_Eclipse', 'Luna_Num', 'Saros_Num',
        'Ecl_Type', 'QSE', 'Gamma', 'Mag_Pen', 'Mag_Um', 'Dur_Pen', 'Dur_Par',
        'Dur_Total', 'Lat', 'Long'
    ]

    # Read catalog (DESI DR1 window: 2020-2022, lines 9705+30)
    df = pd.read_fwf(str(catalog_path), colspecs=colspecs, names=column_names,
                      skiprows=9705, nrows=30)

    # Convert numeric columns
    numeric_cols = ["Gamma", "Mag_Pen", "Mag_Um", "Dur_Pen", "Dur_Par", "Dur_Total"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    # Greatest eclipse is tabulated in Terrestrial Time. Exposure MJDs are
    # UTC, so the catalogue times are converted before anything is compared.
    stamps = (
        df["Calendar_Date"].str.strip() + " "
        + df["TD_of_Greatest_Eclipse"].str.strip()
    ).tolist()
    greatest = Time.strptime(stamps, "%Y %b %d %H:%M:%S", scale="tt")
    df["MJD_TT"] = greatest.mjd
    with warnings.catch_warnings():
        # Leap seconds are not known for future eclipses; astropy keeps the
        # current TT - UTC offset for them and warns.
        warnings.simplefilter("ignore", category=ErfaWarning)
        df["MJD"] = greatest.utc.mjd

    # Add NIGHT column (YYYYMMDD)
    df["NIGHT"] = pd.to_datetime(df["Calendar_Date"], format="%Y %b %d",
                                   errors="coerce").dt.strftime("%Y%m%d").astype("int64")

    # Compute contact times
    df = pd.concat([df, _compute_contact_times(df)], axis=1)

    return df


def _compute_contact_times(df: "pd.DataFrame") -> "pd.DataFrame":
    """Compute eclipse contact times (P1-P4, U1-U4) from durations."""
    import pandas as pd

    # Convert durations to half-widths in days
    half_pen = df["Dur_Pen"] / (2.0 * _MIN_PER_DAY)
    half_par = df["Dur_Par"] / (2.0 * _MIN_PER_DAY)
    half_tot = df["Dur_Total"] / (2.0 * _MIN_PER_DAY)

    # Penumbral times (always present)
    p1 = df["MJD"] - half_pen
    p4 = df["MJD"] + half_pen

    # Umbral times depend on eclipse type
    u1 = np.where(df["Ecl_Type"].str.startswith("N"), np.nan, df["MJD"] - half_par)
    u4 = np.where(df["Ecl_Type"].str.startswith("N"), np.nan, df["MJD"] + half_par)
    u2 = np.where(df["Ecl_Type"].str.startswith(("N", "P")), np.nan, df["MJD"] - half_tot)
    u3 = np.where(df["Ecl_Type"].str.startswith(("N", "P")), np.nan, df["MJD"] + half_tot)

    return pd.DataFrame({"P1": p1, "U1": u1, "U2": u2, "U3": u3, "U4": u4, "P4": p4})


def _exposure_days(metadata: "pd.DataFrame", exptime_col: str | None) -> np.ndarray:
    """Exposure lengths in days, 0 where no usable exposure time is given."""
    import pandas as pd

    if exptime_col is None or exptime_col not in metadata.columns:
        return np.zeros(len(metadata))
    seconds = pd.to_numeric(metadata[exptime_col], errors="coerce").to_numpy(dtype=float)
    seconds = np.where(np.isfinite(seconds) & (seconds > 0), seconds, 0.0)
    return seconds / _SEC_PER_DAY


def _umbral_geometry(ecl_row: "pd.Series") -> tuple[float, float, float, float] | None:
    """Shadow geometry of one eclipse, in units of the lunar radius.

    Returns ``(t0, d0, r_umbra, speed)``: the UTC MJD of greatest eclipse,
    the distance of the Moon's centre from the shadow axis at that time, the
    radius of the umbra, and the Moon's speed across the shadow in lunar
    radii per day. Returns None if the Moon does not enter the umbra.
    """
    gamma = float(ecl_row["Gamma"])
    magnitude = float(ecl_row["Mag_Um"])
    partial_minutes = float(ecl_row["Dur_Par"])
    if not (np.isfinite(gamma) and magnitude > 0 and partial_minutes > 0):
        return None

    d0 = abs(gamma) / _MOON_RADIUS_EARTH_RADII
    # Magnitude is the immersed fraction of the diameter: (R + 1 - d0) / 2
    r_umbra = d0 + 2.0 * magnitude - 1.0
    # First and last umbral contact are at separation R + 1, half the
    # partial duration either side of greatest eclipse
    half_chord = np.sqrt((r_umbra + 1.0) ** 2 - d0 ** 2)
    speed = half_chord / (partial_minutes / 2.0 / _MIN_PER_DAY)
    return float(ecl_row["MJD"]), d0, r_umbra, speed


def _disk_overlap_fraction(distance: np.ndarray, r_umbra: float) -> np.ndarray:
    """Fraction of a unit disk that lies inside a disk of radius ``r_umbra``.

    ``distance`` is the separation of the two centres in the same units.
    """
    d = np.asarray(distance, dtype=float)
    fraction = np.zeros(d.shape)

    # One disk entirely inside the other
    fraction[d <= abs(r_umbra - 1.0)] = min(1.0, r_umbra ** 2)

    # Partial overlap: area of the lens between two intersecting circles
    lens = (d > abs(r_umbra - 1.0)) & (d < r_umbra + 1.0)
    x = d[lens]
    angle_moon = np.arccos(np.clip((x ** 2 + 1.0 - r_umbra ** 2) / (2.0 * x), -1.0, 1.0))
    angle_umbra = np.arccos(
        np.clip((x ** 2 + r_umbra ** 2 - 1.0) / (2.0 * x * r_umbra), -1.0, 1.0)
    )
    kite = 0.5 * np.sqrt(np.clip(
        (-x + 1.0 + r_umbra) * (x + 1.0 - r_umbra)
        * (x - 1.0 + r_umbra) * (x + 1.0 + r_umbra),
        0.0, None,
    ))
    fraction[lens] = (angle_moon + r_umbra ** 2 * angle_umbra - kite) / np.pi
    return fraction


def compute_eclipse_fraction(
    metadata: "pd.DataFrame",
    eclipse_df: "pd.DataFrame" | None = None,
    catalog_path: str | Path | None = None,
    download: bool = True,
    mjd_col: str = "MJD",
    exptime_col: str | None = "EXPTIME",
) -> np.ndarray:
    """
    Compute ECLIPSE_FRAC: the fraction of the lunar disk inside Earth's umbra.

    The value is the area of the Moon's disk covered by the umbra divided by
    the area of the disk, averaged over the time the shutter was open. It
    rises through ingress, peaks at greatest eclipse (1 during totality) and
    falls again through recovery. Outside the umbral phase it is 0.

    This is a geometric quantity. It is 0 throughout the penumbral phases and
    says nothing about how bright the eclipsed Moon is. To flag every
    exposure taken during an eclipse, penumbral phases included, use
    :func:`compute_eclipse_overlap`.

    Parameters
    ----------
    metadata : pd.DataFrame
        Observation metadata. ``mjd_col`` is the UTC MJD at shutter opening.
    eclipse_df : pd.DataFrame | None
        Pre-loaded eclipse catalog. If None, loads from catalog_path. Needs
        the columns ``MJD`` (greatest eclipse, UTC), ``Gamma``, ``Mag_Um``
        and ``Dur_Par`` as returned by :func:`load_eclipse_catalog`.
    catalog_path : str | Path | None
        Path to eclipse catalog. If None, uses default location.
    download : bool, default True
        If True, download eclipse catalog if not found locally.
    mjd_col : str, default "MJD"
        Column holding the UTC MJD at shutter opening.
    exptime_col : str | None, default "EXPTIME"
        Column holding the exposure time in seconds. Rows are averaged over
        ``[MJD, MJD + EXPTIME]``. If the column is absent, or None is passed,
        or a row's value is missing or not positive, the value at ``MJD``
        is returned for that row instead.

    Returns
    -------
    eclipse_frac : np.ndarray
        Array of eclipse fractions (0 to 1) for each observation

    Notes
    -----
    The function always computes from the catalogue. To refresh a stored
    column, assign the result:
    ``metadata["ECLIPSE_FRAC"] = compute_eclipse_fraction(metadata)``.

    **Geometry.** The Moon and the umbra are treated as circular disks, and
    the Moon as crossing the shadow in a straight line at constant speed.
    Working in units of the lunar radius, three catalogue values fix this:

    - ``Gamma`` is the least distance between the Moon's centre and the
      shadow axis in Earth equatorial radii, so ``d0 = |Gamma| / 0.2725076``.
    - The umbral magnitude ``m`` is the immersed fraction of the Moon's
      diameter at greatest eclipse, so the umbral radius is
      ``R = d0 + 2 m - 1``.
    - First and last umbral contact occur at separation ``R + 1``, half the
      partial-phase duration ``T`` either side of greatest eclipse, so the
      speed is ``v = sqrt((R + 1)**2 - d0**2) / (T / 2)``.

    At time ``t`` the separation is ``d = sqrt(d0**2 + (v (t - t0))**2)``
    with ``t0`` the time of greatest eclipse. The fraction is 0 for
    ``d >= R + 1``, 1 for ``d <= R - 1``, and otherwise the area of
    intersection of the two disks divided by ``pi``. The exposure average is
    a trapezoid sum over 512 intervals.

    **Times.** The catalogue tabulates greatest eclipse in Terrestrial Time.
    :func:`load_eclipse_catalog` converts it to UTC, the scale of exposure
    MJDs (TT - UTC was 69.184 s in 2021 and 2022).

    **Approximations.** The umbra is taken as circular with the radius the
    catalogue magnitude implies, the Moon's path as straight and uniform,
    and both radii as constant during the eclipse. Catalogue durations are
    rounded to 0.1 min. Other published predictions use a slightly
    different shadow size, which moves the umbral contacts by up to about
    20 s and changes the fraction by up to about 0.01.
    """
    if eclipse_df is None:
        eclipse_df = load_eclipse_catalog(catalog_path=catalog_path, download=download)

    start = np.asarray(metadata[mjd_col], dtype=float)
    length = _exposure_days(metadata, exptime_col)
    steps = np.linspace(0.0, 1.0, _EXPOSURE_AVERAGE_STEPS + 1)
    eclipse_frac = np.zeros(len(start))

    for _, ecl_row in eclipse_df.iterrows():
        geometry = _umbral_geometry(ecl_row)
        if geometry is None:
            continue
        t0, d0, r_umbra, speed = geometry

        # Exposures whose open interval reaches into the umbral phase. A row
        # with no exposure time has length 0 and is evaluated at ``start``.
        half_umbral = np.sqrt((r_umbra + 1.0) ** 2 - d0 ** 2) / speed
        sel = (start + length > t0 - half_umbral) & (start < t0 + half_umbral)
        if not sel.any():
            continue

        times = start[sel, None] + length[sel, None] * steps
        covered = _disk_overlap_fraction(np.hypot(d0, speed * (times - t0)), r_umbra)
        mean = (
            0.5 * (covered[:, 0] + covered[:, -1]) + covered[:, 1:-1].sum(axis=1)
        ) / _EXPOSURE_AVERAGE_STEPS
        eclipse_frac[sel] = np.maximum(eclipse_frac[sel], mean)

    return eclipse_frac


def compute_eclipse_overlap(
    metadata: "pd.DataFrame",
    eclipse_df: "pd.DataFrame" | None = None,
    catalog_path: str | Path | None = None,
    download: bool = True,
    mjd_col: str = "MJD",
    exptime_col: str | None = "EXPTIME",
) -> np.ndarray:
    """
    Flag exposures taken during a lunar eclipse, penumbral phases included.

    An exposure is flagged if the time its shutter was open overlaps the
    interval from first to last penumbral contact (P1 to P4) of any eclipse
    in the catalog. This is a statement about timing only. An exposure can be
    flagged while :func:`compute_eclipse_fraction` returns 0 for it, because
    the Moon is in the penumbra but not the umbra.

    Parameters
    ----------
    metadata : pd.DataFrame
        Observation metadata. ``mjd_col`` is the UTC MJD at shutter opening.
    eclipse_df : pd.DataFrame | None
        Pre-loaded eclipse catalog. If None, loads from catalog_path. Needs
        the columns ``P1`` and ``P4`` (UTC MJD) as returned by
        :func:`load_eclipse_catalog`.
    catalog_path : str | Path | None
        Path to eclipse catalog. If None, uses default location.
    download : bool, default True
        If True, download eclipse catalog if not found locally.
    mjd_col : str, default "MJD"
        Column holding the UTC MJD at shutter opening.
    exptime_col : str | None, default "EXPTIME"
        Column holding the exposure time in seconds. A row with a usable
        value is flagged if ``[MJD, MJD + EXPTIME]`` shares more than an
        instant with ``[P1, P4]``. Otherwise it is flagged if ``MJD`` lies
        in ``[P1, P4]``.

    Returns
    -------
    overlap : np.ndarray
        Boolean array, True where the exposure overlaps an eclipse
    """
    if eclipse_df is None:
        eclipse_df = load_eclipse_catalog(catalog_path=catalog_path, download=download)

    start = np.asarray(metadata[mjd_col], dtype=float)
    length = _exposure_days(metadata, exptime_col)
    end = start + length
    timed = length > 0
    overlap = np.zeros(len(start), dtype=bool)

    for _, ecl_row in eclipse_df.iterrows():
        p1, p4 = float(ecl_row["P1"]), float(ecl_row["P4"])
        if not (np.isfinite(p1) and np.isfinite(p4)):
            continue
        overlap |= np.where(
            timed,
            (end > p1) & (start < p4),
            (start >= p1) & (start <= p4),
        )

    return overlap


# -------------------------
# Solar flux data configuration
# -------------------------

SOLAR_FLUX_URL = "https://huggingface.co/datasets/mjdowicz/desisky/resolve/main/solarflux-2004-2025.csv"
SOLAR_FLUX_SHA256 = "6d68f5e5ca104de5f342a670e298a26e8b8f4031bab9541c9b3474275dc89ac0"


def load_solar_flux(download: bool = True, verify: bool = True) -> "pd.DataFrame":
    """
    Load daily 10.7 cm solar flux measurements (2004-2025).

    Solar flux data is downloaded on first use from HuggingFace and cached locally
    in ``~/.desisky/data/auxiliary/``. The cached file persists across sessions.

    Parameters
    ----------
    download : bool, default True
        If True and data file doesn't exist, download it automatically
    verify : bool, default True
        If True, verify SHA-256 checksum (when available)

    Returns
    -------
    pd.DataFrame
        Solar flux data with columns:
        - datetime: UTC datetime of measurement
        - fluxobsflux: Observed 10.7 cm solar flux (sfu)

    Raises
    ------
    FileNotFoundError
        If file doesn't exist and download=False
    ImportError
        If pandas is not installed

    Examples
    --------
    >>> from desisky.data import load_solar_flux
    >>> solar_df = load_solar_flux()  # Downloads on first use
    >>> print(solar_df.head())

    Notes
    -----
    Solar flux units are in solar flux units (sfu): 10^-22 W·m^-2·Hz^-1

    The table is returned as stored. A few timestamps appear more than once
    with different values; :func:`attach_solar_flux` reduces each timestamp to
    one value before matching and leaves this table untouched.
    """
    try:
        import pandas as pd
    except ImportError as e:
        raise ImportError(
            "pandas is required for solar flux data. "
            "Install with: pip install pandas"
        ) from e

    # Use auxiliary data directory
    cache_dir = default_root() / "auxiliary"
    cache_dir.mkdir(parents=True, exist_ok=True)
    filepath = cache_dir / "solarflux-2004-2025.csv"

    # Download if needed
    if not filepath.exists():
        if not download:
            raise FileNotFoundError(
                f"Solar flux data not found at {filepath}.\n"
                f"Set download=True to download automatically."
            )
        print(f"Downloading solar flux data (first time only)...")
        print(f"Source: {SOLAR_FLUX_URL}")
        download_file(
            url=SOLAR_FLUX_URL,
            dest=filepath,
            expected_sha256=SOLAR_FLUX_SHA256 if verify else None,
            timeout=120
        )
        print(f"✓ Solar flux data cached at {filepath}")

    # Load CSV
    solar_df = pd.read_csv(filepath)
    solar_df['datetime'] = pd.to_datetime(solar_df['datetime'])

    return solar_df


def _resolve_duplicate_solar_times(sol: "pd.DataFrame") -> "pd.DataFrame":
    """Reduce a solar flux table to one value per timestamp.

    ``sol`` has the columns ``_solar_time`` and ``_solar_flux`` and, when the
    caller named a priority column, ``_priority``. The result has the first
    two columns, is sorted by time and does not depend on the row order of
    ``sol``. The rule is described in the Notes of :func:`attach_solar_flux`.
    """
    import pandas as pd

    # Identical rows are one measurement recorded more than once
    sol = sol.drop_duplicates()
    conflicting = sol.duplicated("_solar_time", keep=False)
    single = sol.loc[~conflicting, ["_solar_time", "_solar_flux"]]
    if not conflicting.any():
        return single.sort_values("_solar_time")

    multiple = sol[conflicting]
    if "_priority" in multiple.columns:
        priority = multiple["_priority"].fillna(-np.inf)
        best = priority.groupby(multiple["_solar_time"]).transform("max")
        multiple = multiple[priority == best]
    finite = np.isfinite(multiple["_solar_flux"].to_numpy(dtype=float))
    resolved = (
        multiple[finite]
        .drop_duplicates(["_solar_time", "_solar_flux"])
        .groupby("_solar_time", as_index=False)["_solar_flux"]
        .median()
    )
    return pd.concat([single, resolved], ignore_index=True).sort_values("_solar_time")


def attach_solar_flux(
    metadata: "pd.DataFrame",
    solar_flux_df: "pd.DataFrame | None" = None,
    mjd_col: str = "MJD",
    solar_time_col: str = "datetime",
    solar_flux_col: str = "fluxobsflux",
    time_tolerance: str = "12h",
    download: bool = True,
    verbose: bool = True,
    solar_priority_col: "str | None" = None,
) -> "pd.DataFrame":
    """
    Add or update SOLFLUX column in metadata using nearest daily solar flux measurements.

    This function performs a nearest-time merge between DESI observation metadata and
    daily 10.7 cm solar flux measurements. The solar flux is a key space weather indicator
    that affects atmospheric properties and can influence sky brightness.

    If ``solar_flux_df`` is not provided, the data will be automatically loaded (and
    downloaded if necessary) using :func:`load_solar_flux`.

    Parameters
    ----------
    metadata : pd.DataFrame
        DESI observation metadata (one row per exposure). Must contain MJD column.
    solar_flux_df : pd.DataFrame | None, default None
        Daily solar flux measurements. If None, data is loaded automatically.
        Must contain datetime and flux columns if provided.
    mjd_col : str, default "MJD"
        Column name for Modified Julian Date in metadata
    solar_time_col : str, default "datetime"
        Column name for datetime in solar_flux_df
    solar_flux_col : str, default "fluxobsflux"
        Column name for solar flux values in solar_flux_df
    time_tolerance : str, default "12h"
        Maximum time separation for valid matches (pandas Timedelta format)
    download : bool, default True
        If True and solar_flux_df is None, download data if not cached
    verbose : bool, default True
        If True, print matching statistics
    solar_priority_col : str | None, default None
        Optional numeric column in solar_flux_df ranking how authoritative
        each measurement is (larger takes precedence). Used only where a
        timestamp has more than one value; see Notes. The table returned by
        :func:`load_solar_flux` has no such column.

    Returns
    -------
    pd.DataFrame
        Copy of metadata with updated SOLFLUX column. Rows are in the same
        order as the input and keep the input index, so the result stays
        aligned with any flux array paired row-for-row with ``metadata``.

    Examples
    --------
    >>> from desisky.data import attach_solar_flux
    >>>
    >>> # Simple usage - auto-loads data
    >>> metadata = attach_solar_flux(metadata)
    Downloading solar flux data (first time only)...
    ✓ Solar flux data cached at ~/.desisky/data/auxiliary/solarflux-2004-2025.csv
    Matched solar-flux values for 9170 / 9176 exposures (tolerance = 12H).
    >>>
    >>> # Or provide your own DataFrame
    >>> import pandas as pd
    >>> solar_df = pd.read_csv('custom_solar_flux.csv')
    >>> solar_df['datetime'] = pd.to_datetime(solar_df['datetime'])
    >>> metadata = attach_solar_flux(metadata, solar_df, time_tolerance="6h")

    Notes
    -----
    - Uses pandas merge_asof for efficient nearest-time matching
    - Returns a copy; original metadata is not modified
    - Row order, index and all other columns are returned unchanged, whether
      or not the observations are in chronological order
    - Unmatched exposures will have NaN in SOLFLUX column
    - Solar flux units are in solar flux units (sfu): 10^-22 W·m^-2·Hz^-1

    Duplicate solar timestamps are reduced to one value before matching, so
    the result does not depend on the row order of ``solar_flux_df``:

    1. Rows with the same timestamp and the same value count once.
    2. If ``solar_priority_col`` is given, only the rows with the highest
       priority at that timestamp are kept (a missing priority ranks lowest).
    3. The value used is the median of the distinct finite values that
       remain. For two values this is their mean.

    ``solar_flux_df`` itself is never modified.
    """
    try:
        import pandas as pd
    except ImportError as e:
        raise ImportError(
            "pandas is required for solar flux enrichment. "
            "Install with: pip install pandas"
        ) from e

    # Auto-load solar flux data if not provided
    if solar_flux_df is None:
        solar_flux_df = load_solar_flux(download=download, verify=True)

    # Make copies to avoid mutating originals. ``meta`` is never sorted or
    # merged, so it keeps the caller's row order, index, columns and dtypes.
    meta = metadata.copy()
    solar_cols = [solar_time_col, solar_flux_col]
    if solar_priority_col is not None:
        solar_cols.append(solar_priority_col)
    sol = solar_flux_df[solar_cols].copy()
    sol.columns = ["_solar_time", "_solar_flux", "_priority"][:len(solar_cols)]
    sol = sol.dropna(subset=["_solar_time", "_solar_flux"])

    # Convert MJD to datetime (UTC), aligning datetime resolutions for pandas
    # merge_asof compatibility
    obs_time = pd.to_datetime(
        meta[mjd_col],
        origin="1858-11-17",
        unit="D"
    ).astype("datetime64[us]")
    sol["_solar_time"] = sol["_solar_time"].astype("datetime64[us]")

    # merge_asof requires both sides sorted by time. The caller's spectra stay
    # in their original order, so the metadata itself must not be reordered:
    # sort a lookup table that holds only each row's position and time.
    lookup = pd.DataFrame({
        "_row": np.arange(len(meta)),
        "_obs_time": obs_time.to_numpy(),
    }).sort_values("_obs_time", kind="stable")
    sol = _resolve_duplicate_solar_times(sol)

    # Nearest-time merge
    matched = pd.merge_asof(
        lookup,
        sol,
        left_on="_obs_time",
        right_on="_solar_time",
        direction="nearest",
        tolerance=pd.Timedelta(time_tolerance)
    )

    # Statistics
    n_total = len(matched)
    n_unmatched = matched["_solar_flux"].isna().sum()
    if verbose:
        print(
            f"Matched solar-flux values for {n_total - n_unmatched} / {n_total} "
            f"exposures (tolerance = {time_tolerance})."
        )

    # Put the matches back in the original row order and assign by position,
    # so the metadata index (which may hold duplicate labels) plays no part.
    matched = matched.sort_values("_row", kind="stable")
    meta["SOLFLUX"] = matched["_solar_flux"].array

    return meta


def add_galactic_coordinates(
    metadata: "pd.DataFrame",
    ra_col: str = "TILERA",
    dec_col: str = "TILEDEC"
) -> "pd.DataFrame":
    """
    Add Galactic coordinates (GALLON, GALLAT) to metadata.

    Converts ICRS (RA/Dec) coordinates to Galactic coordinates (l, b). Galactic
    coordinates are useful for studying the Integrated Starlight (ISL) contribution
    to sky brightness, which varies with position relative to the Galactic plane.

    Parameters
    ----------
    metadata : pd.DataFrame
        Observation metadata with RA and Dec columns
    ra_col : str, default "TILERA"
        Column name for Right Ascension (degrees)
    dec_col : str, default "TILEDEC"
        Column name for Declination (degrees)

    Returns
    -------
    pd.DataFrame
        Copy of metadata with added GALLON and GALLAT columns

    Examples
    --------
    >>> from desisky.data import add_galactic_coordinates
    >>> metadata = add_galactic_coordinates(metadata)
    >>> print(metadata[['TILERA', 'TILEDEC', 'GALLON', 'GALLAT']].head())

    Notes
    -----
    - GALLON: Galactic longitude ℓ (0-360 degrees)
    - GALLAT: Galactic latitude b (-90 to +90 degrees)
    - Uses astropy.coordinates for transformation
    - Returns a copy; original metadata is not modified
    """
    try:
        from astropy.coordinates import SkyCoord
        from astropy import units as u
    except ImportError as e:
        raise ImportError(
            "astropy is required for coordinate transformations. "
            "Install with: pip install astropy"
        ) from e

    meta = metadata.copy()

    # Convert to Galactic coordinates
    coords_icrs = SkyCoord(
        ra=meta[ra_col].values * u.deg,
        dec=meta[dec_col].values * u.deg,
        frame='icrs'
    )
    gal = coords_icrs.galactic

    meta["GALLON"] = gal.l.deg  # Galactic longitude ℓ
    meta["GALLAT"] = gal.b.deg  # Galactic latitude b

    return meta


def add_ecliptic_coordinates(
    metadata: "pd.DataFrame",
    ra_col: str = "TILERA",
    dec_col: str = "TILEDEC"
) -> "pd.DataFrame":
    """
    Add Ecliptic coordinates (ECLLON, ECLLAT) to metadata.

    Converts ICRS (RA/Dec) coordinates to geocentric ecliptic coordinates (λ, β).
    Ecliptic coordinates are useful for modeling zodiacal light, which is
    concentrated along the ecliptic plane.

    Parameters
    ----------
    metadata : pd.DataFrame
        Observation metadata with RA and Dec columns
    ra_col : str, default "TILERA"
        Column name for Right Ascension (degrees)
    dec_col : str, default "TILEDEC"
        Column name for Declination (degrees)

    Returns
    -------
    pd.DataFrame
        Copy of metadata with added ECLLON and ECLLAT columns

    Examples
    --------
    >>> from desisky.data import add_ecliptic_coordinates
    >>> metadata = add_ecliptic_coordinates(metadata)
    >>> print(metadata[['TILERA', 'TILEDEC', 'ECLLON', 'ECLLAT']].head())

    Notes
    -----
    - ECLLON: Ecliptic longitude λ (0-360 degrees)
    - ECLLAT: Ecliptic latitude β (-90 to +90 degrees)
    - Uses geocentric ecliptic frame (Earth-centered, suitable for zodiacal light)
    - Uses astropy.coordinates for transformation
    - Returns a copy; original metadata is not modified
    """
    try:
        from astropy.coordinates import SkyCoord, GeocentricTrueEcliptic
        from astropy import units as u
    except ImportError as e:
        raise ImportError(
            "astropy is required for coordinate transformations. "
            "Install with: pip install astropy"
        ) from e

    meta = metadata.copy()

    # Convert to ICRS
    coords_icrs = SkyCoord(
        ra=meta[ra_col].values * u.deg,
        dec=meta[dec_col].values * u.deg,
        frame='icrs'
    )

    # Transform to geocentric ecliptic
    ecliptic = coords_icrs.transform_to(GeocentricTrueEcliptic())

    meta["ECLLON"] = ecliptic.lon.deg  # Ecliptic longitude λ
    meta["ECLLAT"] = ecliptic.lat.deg  # Ecliptic latitude β

    return meta
