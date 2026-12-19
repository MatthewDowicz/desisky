import os
import pytest
from desisky.io.model_io import REGISTRY

# Force JAX to use CPU for all tests to avoid CUDA out of memory errors
# This must be set BEFORE importing JAX
os.environ['JAX_PLATFORM_NAME'] = 'cpu'


@pytest.fixture(scope="session", autouse=True)
def _ensure_vac_downloaded():
    """
    Ensure VAC file is downloaded once at the start of the test session.

    This allows tests to use download=False while still working in CI.
    The file is downloaded once and reused by all tests in the session.

    Downloads are skipped if:
    - Data dependencies (fitsio, pandas) are not installed
    - File already exists (download_file checks and skips)
    """
    try:
        from desisky.data import SkySpecVAC
        # Download if not present (no-op if already exists)
        vac = SkySpecVAC(version="v1.0", download=True)
        # Verify it exists
        assert vac.path.exists(), f"VAC file not found at {vac.path}"
    except ImportError:
        # Skip if data dependencies not installed (tests will be skipped too)
        pass
    yield


@pytest.fixture(scope="session", autouse=True)
def _clear_registry_at_end():
    """
    Clear the model registry at the end of the test session.

    We use session scope so that models registered during testing (like broadband)
    stay registered throughout the entire test suite. This matches real-world usage
    where models are registered once on import and remain registered.

    Individual tests that need to manipulate the registry (like testing registration
    logic) should save/restore the registry state themselves.
    """
    yield
    REGISTRY.clear()

@pytest.fixture(scope="module", autouse=True)
def _release_compiled_programs():
    """Drop JAX's compiled programs when a test module is done.

    Every program JAX compiles for the CPU keeps several small memory
    mappings, and JAX's caches hold them after the compiled function itself
    is gone. Over a whole test session they add up to the kernel's limit of
    mappings per process (``vm.max_map_count``, 65530 by default), at which
    point the next compilation aborts the interpreter. Clearing the caches
    after each module keeps the count bounded; later tests just recompile.
    """
    yield
    try:
        import jax
    except ImportError:
        return
    jax.clear_caches()


@pytest.fixture
def partitioned_dataset(tmp_path):
    """A small prepared dataset with a split manifest, written to ``tmp_path``.

    90 exposures on 30 nights (three per night: Dark, Moon, Twilight). Nights
    0-19 are train, 20-24 validation and 25-29 test, so every model has 20
    training, 5 validation and 5 reserved test exposures and the InfoVAE has
    60 / 15 / 15. The first pixel of each spectrum is its row number divided
    by 128, so a spectrum identifies its row exactly.

    Returns a namespace with the paths (``flux_npy``, ``flux_npz``,
    ``metadata``, ``metadata_moon``, ``manifest``) and the tables in memory
    (``flux``, ``table``, ``manifest_table``).
    """
    import types

    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(11)
    n_nights, n_pixels = 30, 120
    regime = np.tile(["dark", "moon", "twilight"], n_nights)
    n = len(regime)
    night = np.repeat(20220101 + np.arange(n_nights), 3)
    split = np.repeat(
        np.array(["train"] * 20 + ["validation"] * 5 + ["test"] * 5), 3)

    flux = rng.normal(1.0, 0.1, (n, n_pixels)).astype(np.float32)
    flux[:, 0] = np.arange(n) / 128.0

    table = pd.DataFrame({"NIGHT": night, "EXPID": 70000 + np.arange(n)})
    for column in ["OBSALT", "TRANSPARENCY_GFA", "SUNALT", "SOLFLUX", "ECLLON",
                   "ECLLAT", "GALLON", "GALLAT", "MOONALT", "MOONSEP",
                   "MOONFRAC", "SUNSEP", "ECLIPSE_FRAC", "V", "g", "r", "z"]:
        table[column] = rng.uniform(10.0, 90.0, n)
    table["SOLFLUX"] = rng.uniform(70.0, 200.0, n)

    manifest_table = pd.DataFrame({
        "EXPID": table["EXPID"], "NIGHT": night,
        "source_row": np.arange(n) + 5, "flux_row": np.arange(n),
        "regime": regime, "eclipse_overlap": False, "ECLIPSE_FRAC": 0.0,
        "eligible_infovae": True,
        "eligible_dark_ldm": regime == "dark",
        "eligible_moon_ldm": regime == "moon",
        "eligible_twilight_ldm": regime == "twilight",
        "eligible_moon_mlp": regime == "moon",
        "eligible_ks91": regime == "moon",
        "split": split,
    })

    paths = types.SimpleNamespace(
        directory=tmp_path,
        flux_npy=tmp_path / "flux_clean.npy",
        flux_npz=tmp_path / "flux_clean.npz",
        metadata=tmp_path / "metadata_clean.csv",
        metadata_moon=tmp_path / "metadata_moon.csv",
        manifest=tmp_path / "split_manifest.csv",
        flux=flux, table=table, manifest_table=manifest_table,
    )
    np.save(paths.flux_npy, flux)
    np.savez(paths.flux_npz, flux=flux)
    table.to_csv(paths.metadata, index=False)
    # The Moon table is in a different row order from the master dataset.
    moon = table[regime == "moon"].sample(frac=1.0, random_state=3)
    moon.to_csv(paths.metadata_moon, index=False)
    manifest_table.to_csv(paths.manifest, index=False)
    return paths
