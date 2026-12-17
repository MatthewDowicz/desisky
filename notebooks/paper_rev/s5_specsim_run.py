# Step 2 (SpecSim): simulated target S/N for the 849 Dark LDM validation exposures under three
# skies -- the measured DESI sky, the static SpecSim dark template, and 64 Dark-LDM draws -- with the
# source (SpecSim default: flat 22 AB mag point source), instrument, recorded exposure time and
# airmass held fixed. Same code path and seeds as the draft's Section 6 run; results cached for
# s5_specsim_figs.py (new Figs. 11-12).
from rev_common import *
import time
import astropy.units as u
import desimodel.io
os.environ.setdefault("DESIMODEL", os.path.dirname(desimodel.io.datadir()))
import specsim.simulator, specsim.config

K_DRAWS, SEED = 64, 2027
SB_UNIT = u.Unit("1e-17 erg / (Angstrom arcsec2 cm2 s)")

def make_simulator():
    """DESI simulator, one fiber, moon down, fiber-positioning offset fixed at zero (deterministic)."""
    cfg = specsim.config.load_config("desi")
    cfg.instrument.offset.sigma1d = "0 um"
    sim = specsim.simulator.Simulator(cfg, num_fibers=1, verbose=False)
    assert sim.atmosphere.moon is None or not sim.atmosphere.moon.visible
    return sim

CLIP = {"spectra": 0, "spectra_clipped": 0, "pixels": 0, "pixels_clipped": 0}
def set_sky(sim, kind, sb=None, airmass=1.0):
    atm = sim.atmosphere; atm.airmass = float(airmass)
    if kind == "template":
        atm._extinct_emission = True; atm.condition = "dark"
    else:   # inject a total sky spectrum as observed (no further extinction), negatives clipped to 0
        sb = np.asarray(sb, dtype=float); n_neg = int((sb < 0).sum())
        CLIP["spectra"] += 1; CLIP["spectra_clipped"] += int(n_neg > 0); CLIP["pixels"] += sb.size; CLIP["pixels_clipped"] += n_neg
        wl_sim = sim.simulated["wavelength"].quantity.to(u.Angstrom).value
        atm._extinct_emission = False
        atm._surface_brightness_dict["desisky"] = np.interp(wl_sim, wl, np.clip(sb, 0, None)) * SB_UNIT
        atm.condition = "desisky"

def run(sim, t, X, kind, sb=None, curves=False):
    sim.observation.exposure_time = float(t) * u.s
    set_sky(sim, kind, sb, X); sim.simulate()
    out = {}
    for cam in sim.instrument.cameras:
        tab = sim.camera_output[sim.instrument.cameras.index(cam)]
        snr_bin = tab["num_source_electrons"][:, 0] / np.sqrt(tab["variance_electrons"][:, 0])
        out[cam.name] = (tab["wavelength"].quantity.to(u.Angstrom).value, np.asarray(snr_bin)) if curves \
            else float(np.sqrt(np.sum(snr_bin ** 2)))
    return out

meta_v, flux_real, cond_v, n_train = regime_split("dark")
N = len(meta_v)
flux_gen = sample_batched(loa_sampler("dark", 50), np.repeat(cond_v, K_DRAWS, axis=0), SEED).reshape(N, K_DRAWS, -1)
neg = flux_gen < 0
print(f"{N} Dark validation exposures x {K_DRAWS} draws; negative pixels in draws {100 * neg.mean():.4f}%, "
      f"draws with any negative pixel {100 * neg.any(axis=2).mean():.1f}%; measured spectra {100 * (flux_real < 0).mean():.4f}%", flush=True)

sim = make_simulator(); CAMS = [cam.name for cam in sim.instrument.cameras]
src = sim.source
print("source:", getattr(src, "name", "?"), "| type", getattr(src, "type_name", "?"), "| cameras", CAMS, flush=True)
a, b = run(sim, 1000.0, 1.2, "template"), run(sim, 1000.0, 1.2, "template")
assert all(a[c] == b[c] for c in CAMS), "specsim is not deterministic"
snr_template = np.zeros((N, len(CAMS))); snr_real = np.zeros_like(snr_template); snr_gen = np.zeros((N, K_DRAWS, len(CAMS)))
t0 = time.time()
for i, row in meta_v.iterrows():
    t, X = float(row["EXPTIME"]), float(row["AIRMASS"])
    snr_template[i] = [run(sim, t, X, "template")[c] for c in CAMS]
    s = run(sim, t, X, "inject", flux_real[i]); snr_real[i] = [s[c] for c in CAMS]
    for k in range(K_DRAWS):
        s = run(sim, t, X, "inject", flux_gen[i, k]); snr_gen[i, k] = [s[c] for c in CAMS]
    if i % 50 == 0: print(f"  {i + 1}/{N} exposures, {time.time() - t0:.0f} s", flush=True)
print(f"clipping: {CLIP['spectra_clipped']} of {CLIP['spectra']} injected spectra had negative pixels; "
      f"{100 * CLIP['pixels_clipped'] / CLIP['pixels']:.4f}% of pixels clipped to 0; NaN S/N among draws: {int(np.isnan(snr_gen).sum())}")
np.savez(f"{CACHE}/specsim_dark.npz", snr_template=snr_template, snr_real=snr_real, snr_gen=snr_gen, cams=np.array(CAMS),
         expid=meta_v.EXPID.to_numpy(), exptime=meta_v.EXPTIME.to_numpy(float), airmass=meta_v.AIRMASS.to_numpy(float),
         k_draws=K_DRAWS, seed=SEED)

# Worked example (new Fig. 11): the exposure closest to the population medians of log f for both skies.
f_t = (snr_real / snr_template) ** 2; f_g = np.nanmedian((snr_real[:, None, :] / snr_gen) ** 2, axis=1)
lt, lg = np.log10(f_t), np.log10(f_g)
I = int(np.argmin(np.abs(lt - np.median(lt, 0)).sum(1) + np.abs(lg - np.median(lg, 0)).sum(1)))
row = meta_v.iloc[I]; t, X = float(row["EXPTIME"]), float(row["AIRMASS"])
c_t = run(sim, t, X, "template", curves=True); c_r = run(sim, t, X, "inject", flux_real[I], curves=True)
c_g = [run(sim, t, X, "inject", flux_gen[I, k], curves=True) for k in range(K_DRAWS)]
np.savez(f"{CACHE}/specsim_curves.npz", **{f"wl_{c}": c_r[c][0] for c in CAMS}, **{f"real_{c}": c_r[c][1] for c in CAMS},
         **{f"tmpl_{c}": c_t[c][1] for c in CAMS}, **{f"gen_{c}": np.stack([g[c][1] for g in c_g]) for c in CAMS},
         val_row=I, expid=int(row["EXPID"]), night=int(row["NIGHT"]), exptime=t, airmass=X, obsalt=float(row["OBSALT"]))
print(f"Fig. 11 exposure: val row {I}, EXPID {int(row['EXPID'])}, NIGHT {int(row['NIGHT'])}, t = {t:.0f} s, airmass {X:.2f}")
print("DONE s5_specsim_run")
