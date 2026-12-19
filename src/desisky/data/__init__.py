# SPDX-FileCopyrightText: 2025-present MatthewDowicz <mjdowicz@gmail.com>
#
# SPDX-License-Identifier: MIT

from .skyspec import SkySpecVAC, load_skyspec_vac, REGISTRY, DataSpec
from ._core import default_root, download_file, sha256sum
from ._splits import get_validation_mask
from ._manifest import (
    SplitManifest,
    SplitManifestError,
    SplitSelection,
    load_split_manifest,
    locate_by_expid,
)
from ._enrich import (
    compute_vband_magnitudes,
    load_eclipse_catalog,
    compute_eclipse_fraction,
    compute_eclipse_overlap,
    load_solar_flux,
    attach_solar_flux,
    add_galactic_coordinates,
    add_ecliptic_coordinates,
)
from ._quality import filter_known_contamination, KNOWN_BAD_PERIODS
from ._spectral import (
    measure_airglow_intensities,
    compute_broadband_mags,
    LINE_BANDS,
    AIRGLOW_CDF_NAMES,
    BROADBAND_NAMES,
    FLUX_SCALE,
)

__all__ = [
    "SkySpecVAC",
    "load_skyspec_vac",
    "REGISTRY",
    "DataSpec",
    "default_root",
    "download_file",
    "sha256sum",
    "compute_vband_magnitudes",
    "load_eclipse_catalog",
    "compute_eclipse_fraction",
    "compute_eclipse_overlap",
    "load_solar_flux",
    "attach_solar_flux",
    "add_galactic_coordinates",
    "add_ecliptic_coordinates",
    "filter_known_contamination",
    "KNOWN_BAD_PERIODS",
    "get_validation_mask",
    "SplitManifest",
    "SplitManifestError",
    "SplitSelection",
    "load_split_manifest",
    "locate_by_expid",
    "measure_airglow_intensities",
    "compute_broadband_mags",
    "LINE_BANDS",
    "AIRGLOW_CDF_NAMES",
    "BROADBAND_NAMES",
    "FLUX_SCALE",
]
