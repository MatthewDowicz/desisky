# Shared setup for the JCAP revision figures (12 main + A1-A3): Loa checkpoints (VAE laced-dew-35,
# LDM dark/moon/twilight EMA, broadband_moon_v2), frozen splits, the ten observables, and the one
# colour/style convention used by every figure. Outputs go to paper_rev/{figs,tables,cache}.
import os, json
NB = "/home/mdowicz/desisky/notebooks"
REV = f"{NB}/paper_rev"
FIGS, TABLES, CACHE = f"{REV}/figs", f"{REV}/tables", f"{REV}/cache"
for _d in (FIGS, TABLES, CACHE): os.makedirs(_d, exist_ok=True)
os.chdir(NB)
import numpy as np, pandas as pd
import jax, jax.numpy as jnp, jax.random as jr, equinox as eqx
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator
from desisky.io import load_model
from desisky.inference import LatentDiffusionSampler
from desisky.data import compute_broadband_mags, measure_airglow_intensities
from desisky.scripts.train_ldm import CONDITIONING_COLS

# ---- style: one convention for all figures (checklist Section 2) -------------------------
FIG_W = 6.1                      # JCAP text width (440 pt) in inches; figures are drawn at final size
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "figure.dpi": 120, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300,
})
REGIMES = ["dark", "moon", "twilight"]                       # always in this order
REGIME_LABEL = {"dark": "Dark", "moon": "Moon", "twilight": "Twilight"}
REGIME_COLORS = {"dark": "#0072B2", "moon": "#E69F00", "twilight": "#009E73"}   # regime / that regime's LDM
REGIME_LS = {"dark": "-", "moon": (0, (5, 1.5)), "twilight": (0, (1.2, 1.2))}   # grayscale cue in data-only plots
C_MEAS = "#222222"               # measured DESI reference
C_MEAS_FILL = "#D9D9D9"          # pale gray fill for a reference histogram (dark edge = C_MEAS)
C_VAE = "#CC79A7"                # shared InfoVAE reconstruction
C_MLP = "#8C564B"                # moonlit broadband MLP
C_SPECSIM = "#665191"            # SpecSim baseline
C_UNASSIGNED = "#BDBDBD"         # unassigned exposures
C_GUIDE = "#777777"              # identity / zero / unity guide lines
GUIDE_LS = (0, (1, 1.5))         # fine dotted
DASH = (0, (4, 1.6))             # model median / reconstruction
DASHDOT = (0, (5, 1.5, 1, 1.5))  # SpecSim baseline
FLUX_UNIT = r"$10^{-17}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$ arcsec$^{-2}$"
FLUX_LABEL = "Sky surface brightness\n(" + FLUX_UNIT + ")"
INT_UNIT = r"$10^{-17}$ erg s$^{-1}$ cm$^{-2}$ arcsec$^{-2}$"
MAG_UNIT = r"mag arcsec$^{-2}$"

def save_fig(fig, name, **kw):
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIGS}/{name}.{ext}", dpi=300 if ext == "pdf" else 200, bbox_inches="tight", **kw)
    print(f"saved figs/{name}.pdf", flush=True)

def minor(ax):
    ax.xaxis.set_minor_locator(AutoMinorLocator()); ax.yaxis.set_minor_locator(AutoMinorLocator())

def panel_label(ax, s, x=0.03, y=0.95, **kw):
    ax.text(x, y, s, transform=ax.transAxes, ha="left", va="top", **kw)

# ---- checkpoints and data --------------------------------------------------------------
VAE_LOA = "laced-dew-35.eqx"
BB_LOA = "broadband_moon_v2.eqx"          # the MLP whose validation RMSEs are quoted in the paper
LDM_LOA = {k: f"ldm_{k}_ema.eqx" for k in REGIMES}
LDM_SEED, LDM_VAL_SPLIT = 42, 0.1
TRAIN_META, TRAIN_FLUX, MOON_META = "metadata_clean.csv", "flux_clean.npy", "metadata_moon.csv"
LDM_VAL_FILE, VAE_VAL_FILE, BB_VAL_FILE = "ldm_loa_val_expids.csv", "vae_val_expids_loa.csv", "broadband_val_expids_v2_loa.csv"
BB_FEATURES = ["MOONSEP", "OBSALT", "MOONALT", "MOONFRAC", "TRANSPARENCY_GFA", "ECLIPSE_FRAC"]

# Same regime cuts as train_ldm.py VARIANT_FILTERS and Section 2 of the paper.
VARIANT_FILTERS = {
    "dark": lambda m: (m["SUNALT"] < -20) & (m["MOONALT"] < -5) & (m["TRANSPARENCY_GFA"] > 0),
    "moon": lambda m: ((m["SUNALT"] < -20) & (m["MOONALT"] > 5) & (m["MOONFRAC"] > 0.5)
                       & (m["MOONSEP"] <= 90) & (m["TRANSPARENCY_GFA"] > 0)),
    "twilight": lambda m: ((m["SUNALT"] > -20) & (m["MOONALT"] <= -5) & (m["SUNSEP"] <= 110)
                           & (m["TRANSPARENCY_GFA"] > 0)),
}

wl = np.linspace(3600.0, 9824.0, 7781)
meta_train = pd.read_csv(TRAIN_META)
flux_train = np.load(TRAIN_FLUX, mmap_mode="r")
assert len(meta_train) == flux_train.shape[0] == 19937 and meta_train.EXPID.is_unique
REGIME_OF = np.full(len(meta_train), "unassigned", dtype=object)
for _k in REGIMES: REGIME_OF[VARIANT_FILTERS[_k](meta_train).to_numpy()] = _k

def header(path):
    with open(path, "rb") as fh:
        return json.loads(fh.readline())

def rows_to_flux(rows):
    """flux_train rows in the given (unsorted) order; mmap indexing needs sorted rows."""
    rows = np.asarray(rows); order = np.argsort(rows)
    f = np.asarray(flux_train[rows[order]], dtype=np.float32)
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    return f[inv]

# ---- splits (replayed from the training code and checked against the frozen EXPID lists) ----
def vae_split():
    """(train_rows, val_rows) of meta_train for the shared InfoVAE: val = last 10% of the seed-42
    permutation of all 19,937 exposures (stored as val_expids in the checkpoint header)."""
    hdr = header(VAE_LOA)["training"]
    n = len(meta_train); n_val = int(hdr["val_split"] * n)
    perm = np.random.default_rng(hdr["seed"]).permutation(n)
    val_rows, train_rows = np.sort(perm[n - n_val:]), np.sort(perm[:n - n_val])
    assert set(meta_train.EXPID.iloc[val_rows]) == set(hdr["val_expids"]) == set(pd.read_csv(VAE_VAL_FILE).EXPID)
    return train_rows, val_rows

def ldm_split(kind):
    """Replay train_ldm.py's 90/10 split (numpy seed 42, first 10% of the permutation = val).
    Returns (train_rows, val_rows, cond_train, cond_val) with rows indexing meta_train, in
    permutation order. Checked against the checkpoint's conditioning scaler and the frozen list."""
    sub = meta_train[VARIANT_FILTERS[kind](meta_train)]
    cond = sub[CONDITIONING_COLS[kind]].to_numpy(np.float32)
    ok = np.isfinite(cond).all(axis=1); sub, cond = sub[ok], cond[ok]
    N = len(sub); n_val = int(LDM_VAL_SPLIT * N)
    perm = np.random.default_rng(LDM_SEED).permutation(N)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    sc = header(LDM_LOA[kind])["training"]["conditioning_scaler"]
    assert sc["columns"] == CONDITIONING_COLS[kind]
    assert np.allclose(cond[tr_idx].mean(0), sc["mean"], atol=1e-3) and \
           np.allclose(cond[tr_idx].std(0), sc["scale"], atol=1e-3), f"{kind}: replayed split != checkpoint scaler"
    rows = sub.index.to_numpy()
    frozen = pd.read_csv(LDM_VAL_FILE); frozen = frozen[frozen.regime == kind].EXPID.to_numpy()
    assert set(frozen) == set(meta_train.EXPID.iloc[rows[val_idx]]), f"{kind}: replayed split differs from {LDM_VAL_FILE}"
    return rows[tr_idx], rows[val_idx], cond[tr_idx], cond[val_idx]

def regime_split(kind):
    """(meta_val, flux_val, cond_val, n_train) for a regime's LDM validation exposures."""
    tr, va, _, cond_val = ldm_split(kind)
    return meta_train.iloc[va].reset_index(drop=True), rows_to_flux(va), cond_val, len(tr)

def bb_split():
    """(meta_moon, train_idx, val_idx) for the broadband MLP: torch random_split(seed 42, 30%) on
    metadata_moon.csv, as in train_broadband.py; checked against the frozen validation EXPIDs."""
    import torch
    from torch.utils.data import random_split
    mm = pd.read_csv(MOON_META); n = len(mm); n_val = int(0.3 * n)
    _, val_set = random_split(range(n), [n - n_val, n_val], generator=torch.Generator().manual_seed(42))
    val_idx = np.sort(np.asarray(val_set.indices))
    assert set(mm.EXPID.iloc[val_idx]) == set(pd.read_csv(BB_VAL_FILE).EXPID)
    assert set(mm.EXPID) == set(meta_train.EXPID[VARIANT_FILTERS["moon"](meta_train)])
    return mm, np.setdiff1d(np.arange(n), val_idx), val_idx

# ---- models ------------------------------------------------------------------------------
def loa_sampler(kind, num_steps=50):
    return LatentDiffusionSampler(f"ldm_{kind}", ldm_path=LDM_LOA[kind], vae_path=VAE_LOA, num_steps=num_steps)

def sample_batched(sampler, cond, seed, batch=2048, guidance=1.0):
    chunks, key = [], jr.PRNGKey(seed)
    for start in range(0, len(cond), batch):
        key, sub = jr.split(key)
        chunks.append(np.asarray(sampler.sample(key=sub, conditioning=jnp.asarray(cond[start:start + batch]),
                                                guidance_scale=guidance)))
    return np.concatenate(chunks)

# ---- the ten observables: identical routines for measured, reconstructed and generated spectra ----
BANDS = ["V", "g", "r", "z"]
LINE_KEYS = ["OI 5577", "Na I D", "OI doublet", "OH", "O2(0-1)", "NI 5200"]
FEAT_KEYS = BANDS + LINE_KEYS
FEAT_LABEL = {"V": "$V$", "g": "$g$", "r": "$r$", "z": "$z$", "OI 5577": "[O I] 5577", "Na I D": "Na I D",
              "OI doublet": "[O I] 6300+6364", "OH": "OH (summed)", "O2(0-1)": r"O$_2$(0–1)", "NI 5200": "[N I] 5200"}
FEAT_TEX = {"V": "$V$", "g": "$g$", "r": "$r$", "z": "$z$", "OI 5577": r"[O\,\textsc{i}] 5577", "Na I D": r"Na\,\textsc{i}\,D",
            "OI doublet": r"[O\,\textsc{i}] 6300+6364", "OH": "OH (summed)", "O2(0-1)": r"O$_2$(0--1)", "NI 5200": r"[N\,\textsc{i}] 5200"}
IS_MAG = {k: k in BANDS for k in FEAT_KEYS}
FI = {k: i for i, k in enumerate(FEAT_KEYS)}

def features(f):
    """(N, 10) array: V, g, r, z (AB mag arcsec^-2; Bessell V, DECam g/r/z) and the six
    continuum-subtracted intensities (1e-17 erg s^-1 cm^-2 arcsec^-2), in FEAT_KEYS order."""
    f = np.asarray(f)
    mags = compute_broadband_mags(wl, f)
    lines = measure_airglow_intensities(wl, f)
    return np.column_stack([mags] + [lines[c].to_numpy() for c in LINE_KEYS])

# ---- calibration helpers -----------------------------------------------------------------
def pit_values(obs, draws, rng=None):
    """Empirical rank: fraction of draws below the measured value (ties broken uniformly)."""
    rng = np.random.default_rng(0) if rng is None else rng
    below = (draws < obs[:, None]).sum(axis=1); equal = (draws == obs[:, None]).sum(axis=1)
    return (below + rng.uniform(0, 1, size=len(obs)) * equal) / draws.shape[1]

def coverage(obs, draws, level):
    lo = np.percentile(draws, 50 * (1 - level), axis=1); hi = np.percentile(draws, 50 * (1 + level), axis=1)
    return np.mean((obs >= lo) & (obs <= hi))

def expected_coverage(K, level):
    i = 0.5 * (1 - level) * (K - 1); j = 0.5 * (1 + level) * (K - 1)
    return (j - i) / (K + 1)
