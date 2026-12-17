# Shared setup for the Loa (DR2) paper figures: VAE laced-dew-35 + LDM dark/moon/twilight EMA
# checkpoints, trained on notebooks/metadata_clean.csv + flux_clean.npy (19,937 exposures).
import os; os.chdir('/home/mdowicz/desisky/notebooks')
import json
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

SCRATCH = '/tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad'
SFX = "_loa"
FIG_W = 8
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "figure.dpi": 110, "axes.linewidth": 0.6,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
})
C_REAL, C_GEN, C_PRED, C_SPECSIM = "0.25", "#2ca02c", "#d95f02", "#7570b3"
C_OBS, C_RECON, C_RESID = C_REAL, C_GEN, C_REAL
DASH = (0, (3, 1.5))
FLUX_UNIT = r"Flux ($10^{-17}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$)"
# Okabe-Ito regime colours, same as the data figures.
REGIME_COLORS = {"dark": "#0072B2", "moon": "#D55E00", "twilight": "#009E73"}

def save_fig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{name}.{ext}", dpi=200, bbox_inches="tight")

# ---- Loa checkpoint set ---------------------------------------------------------------
VAE_LOA = "laced-dew-35.eqx"
BB_LOA = "broadband_moon.eqx"
LDM_LOA = {k: f"ldm_{k}_ema.eqx" for k in ("dark", "moon", "twilight")}
LDM_SEED, LDM_VAL_SPLIT = 42, 0.1
TRAIN_META = "metadata_clean.csv"
TRAIN_FLUX = "flux_clean.npy"
MOON_META = "metadata_moon.csv"
VAL_EXPIDS_FILE = "ldm_loa_val_expids.csv"

# Same regime cuts as train_ldm.py VARIANT_FILTERS and Section 2.2 of the paper.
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
assert len(meta_train) == flux_train.shape[0] == 19937

def header(path):
    with open(path, "rb") as fh:
        return json.loads(fh.readline())

def rows_to_flux(rows):
    """flux_train rows in the given (unsorted) order; mmap indexing needs sorted rows."""
    rows = np.asarray(rows)
    order = np.argsort(rows)
    f = np.asarray(flux_train[rows[order]], dtype=np.float32)
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    return f[inv]

def regime_split(kind):
    """Replay train_ldm.py's 90/10 split (numpy seed 42, first 10% of the permutation = val).

    Returns (meta_val, flux_val, cond_val, n_train). Checked against the checkpoint's
    conditioning scaler (train-subset mean/std) and the frozen EXPID list."""
    sub = meta_train[VARIANT_FILTERS[kind](meta_train)]
    cond = sub[CONDITIONING_COLS[kind]].to_numpy(np.float32)
    ok = np.isfinite(cond).all(axis=1)
    sub, cond = sub[ok], cond[ok]
    N = len(sub); n_val = int(LDM_VAL_SPLIT * N)
    perm = np.random.default_rng(LDM_SEED).permutation(N)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    sc = header(LDM_LOA[kind])["training"]["conditioning_scaler"]
    assert sc["columns"] == CONDITIONING_COLS[kind]
    assert np.allclose(cond[tr_idx].mean(0), sc["mean"], atol=1e-3) and \
           np.allclose(cond[tr_idx].std(0), sc["scale"], atol=1e-3), f"{kind}: replayed split != checkpoint scaler"
    rows = sub.index.to_numpy()[val_idx]
    meta_val = sub.iloc[val_idx].reset_index(drop=True)
    if os.path.exists(VAL_EXPIDS_FILE):
        frozen = pd.read_csv(VAL_EXPIDS_FILE)
        frozen = frozen[frozen.regime == kind].EXPID.to_numpy()
        if len(frozen):
            assert set(frozen) == set(meta_val.EXPID), f"{kind}: replayed split differs from {VAL_EXPIDS_FILE}"
    return meta_val, rows_to_flux(rows), cond[val_idx], N - n_val

def freeze_val_expids():
    rows = []
    for kind in ("dark", "moon", "twilight"):
        m, _, _, _ = regime_split(kind)
        rows.append(pd.DataFrame({"regime": kind, "EXPID": m.EXPID.to_numpy()}))
    pd.concat(rows).to_csv(VAL_EXPIDS_FILE, index=False)

def loa_sampler(kind, num_steps=50):
    return LatentDiffusionSampler(f"ldm_{kind}", ldm_path=LDM_LOA[kind], vae_path=VAE_LOA,
                                  num_steps=num_steps)

def sample_batched(sampler, cond, seed, batch=2048, guidance=1.0):
    chunks, key = [], jr.PRNGKey(seed)
    for start in range(0, len(cond), batch):
        key, sub = jr.split(key)
        chunks.append(np.asarray(sampler.sample(key=sub, conditioning=jnp.asarray(cond[start:start + batch]),
                                                guidance_scale=guidance)))
    return np.concatenate(chunks)

BANDS = ["V", "g", "r", "z"]
LINE_KEYS = ["OI 5577", "Na I D", "OI doublet", "OH", "O2(0-1)", "NI 5200"]
LINE_SHORT = ["[O I] 5577", "Na I D", "[O I] 6300+6364", "OH", r"O$_2$(0–1)", "[N I] 5200"]
FEAT_LABELS = ([f"{b} band" for b in BANDS] +
               ["[O I] 5577", "Na I D", "[O I] 6300 + 6364", "OH (all bands)", "O$_2$(0–1)", "[N I] 5200"])

def features(wl, f):
    mags = compute_broadband_mags(wl, f)
    lines = measure_airglow_intensities(wl, f)
    return np.column_stack([mags] + [lines[c].to_numpy() for c in LINE_KEYS])

# ---- calibration helpers ---------------------------------------------------------------
def pit_values(obs, draws, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    below = (draws < obs[:, None]).sum(axis=1)
    equal = (draws == obs[:, None]).sum(axis=1)
    return (below + rng.uniform(0, 1, size=len(obs)) * equal) / draws.shape[1]

def coverage(obs, draws, level):
    lo = np.percentile(draws, 50 * (1 - level), axis=1)
    hi = np.percentile(draws, 50 * (1 + level), axis=1)
    return np.mean((obs >= lo) & (obs <= hi))

def expected_coverage(K, level):
    i = 0.5 * (1 - level) * (K - 1); j = 0.5 * (1 + level) * (K - 1)
    return (j - i) / (K + 1)

if __name__ == "__main__":
    freeze_val_expids()
    for kind in ("dark", "moon", "twilight"):
        m, f, c, n_tr = regime_split(kind)
        print(f"{kind:9s} {n_tr} train / {len(m)} held-out, nights {m.NIGHT.min()}-{m.NIGHT.max()}, flux {f.shape}")
    print("frozen", VAL_EXPIDS_FILE)
