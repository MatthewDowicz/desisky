# Figures 20-21 (Section 6.3) with the Loa checkpoint set: specsim exposure-time factors for the
# 849 held-out dark exposures (template vs 64 desisky draws each) and the representative S/N curves.
import sys; sys.path.insert(0, '/tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad')
from loa_common import *
import astropy.units as u
import desimodel.io
os.environ.setdefault("DESIMODEL", os.path.dirname(desimodel.io.datadir()))
import specsim.simulator, specsim.config

FIG_W = 6.3
plt.rcParams.update({"xtick.direction": "out", "ytick.direction": "out", "xtick.top": False, "ytick.right": False})
K_DRAWS_63, SEED = 64, 2026
SB_UNIT = u.Unit("1e-17 erg / (Angstrom arcsec2 cm2 s)")

def make_simulator():
    """DESI simulator, one fiber, moon down, fiber-positioning offset fixed at zero (deterministic)."""
    cfg = specsim.config.load_config("desi")
    cfg.instrument.offset.sigma1d = "0 um"
    sim = specsim.simulator.Simulator(cfg, num_fibers=1, verbose=False)
    assert sim.atmosphere.moon is None or not sim.atmosphere.moon.visible
    return sim

def regrid_to_specsim(sim, wl_desi, sb_desi):
    wl_sim = sim.simulated["wavelength"].quantity.to(u.Angstrom).value
    return np.interp(wl_sim, np.asarray(wl_desi), np.asarray(sb_desi))

CLIP_STATS = {"spectra": 0, "spectra_clipped": 0, "pixels": 0, "pixels_clipped": 0}
def set_sky(sim, kind, wl_desi=None, sb_desi=None, airmass=1.0):
    atm = sim.atmosphere; atm.airmass = float(airmass)
    if kind == "template":
        atm._extinct_emission = True; atm.condition = "dark"
    elif kind == "inject":
        sb = np.asarray(sb_desi, dtype=float); n_neg = int((sb < 0).sum())
        CLIP_STATS["spectra"] += 1; CLIP_STATS["spectra_clipped"] += int(n_neg > 0)
        CLIP_STATS["pixels"] += sb.size; CLIP_STATS["pixels_clipped"] += n_neg
        atm._extinct_emission = False
        atm._surface_brightness_dict["desisky"] = regrid_to_specsim(sim, wl_desi, np.clip(sb, 0, None)) * SB_UNIT
        atm.condition = "desisky"
    else:
        raise ValueError(kind)

def camera_snr(sim):
    out = {}
    for cam in sim.instrument.cameras:
        tab = sim.camera_output[sim.instrument.cameras.index(cam)]
        snr_bin = tab["num_source_electrons"][:, 0] / np.sqrt(tab["variance_electrons"][:, 0])
        out[cam.name] = float(np.sqrt(np.sum(snr_bin ** 2)))
    return out

def run_exposure(sim, exptime_s, airmass, kind, wl_desi=None, sb_desi=None):
    sim.observation.exposure_time = float(exptime_s) * u.s
    set_sky(sim, kind, wl_desi, sb_desi, airmass); sim.simulate()
    return camera_snr(sim)

def exposure_time_factor(snr_real, snr_model):
    return (np.asarray(snr_real) / np.asarray(snr_model)) ** 2

# ---- held-out dark exposures + desisky draws ----
meta_63, flux_real_63, cond_63, n_train = regime_split("dark")
wl_d = wl
print(f"Sec. 6.3 uses the {len(meta_63)} dark held-out exposures ({n_train} train), nights {meta_63.NIGHT.min()}-{meta_63.NIGHT.max()}", flush=True)
sampler_dark = loa_sampler("dark", 50)
flux_gen_63 = sample_batched(sampler_dark, np.repeat(cond_63, K_DRAWS_63, axis=0), SEED + 1).reshape(len(meta_63), K_DRAWS_63, -1)
print("flux_gen_63:", flux_gen_63.shape, flush=True)

def negative_pixel_report(name, wl_grid, spectra):
    spectra = np.asarray(spectra).reshape(-1, spectra.shape[-1]); neg = spectra < 0
    print(f"{name}: {len(spectra):,} spectra | pixels < 0: {100 * neg.mean():.4f}% | spectra with any < 0: {100 * neg.any(axis=1).mean():.1f}% | min = {spectra.min():.3f}")
    for lo, hi in [(3600, 4000), (4000, 5000), (5000, 7000), (7000, 9000), (9000, 9824)]:
        w = (wl_grid >= lo) & (wl_grid < hi); print(f"    {lo}-{hi} A: {100 * neg[:, w].mean():.4f}% of pixels negative")
    return neg
_ = negative_pixel_report("real dark (6.3 subset)", wl_d, flux_real_63)
neg_gen_63 = negative_pixel_report("desisky dark draws (6.3)", wl_d, flux_gen_63)
fig, ax = plt.subplots(figsize=(FIG_W, 1.8))
ax.plot(wl_d, 100 * neg_gen_63.mean(axis=0), color=C_GEN, lw=0.8)
ax.set_xlabel(r"Wavelength ($\rm\AA$)"); ax.set_ylabel("Draws < 0 (%)"); fig.tight_layout()
save_fig(fig, f"fig_63_negative_pixels{SFX}"); plt.close(fig)

# ---- specsim loop ----
sim = make_simulator()
CAMS = [cam.name for cam in sim.instrument.cameras]
_a = run_exposure(sim, 1000.0, 1.2, "template"); _b = run_exposure(sim, 1000.0, 1.2, "template")
assert all(_a[c] == _b[c] for c in CAMS), "specsim is not deterministic"
print("determinism check passed", flush=True)
snr_template = np.zeros((len(meta_63), len(CAMS))); snr_real = np.zeros_like(snr_template)
snr_gen = np.zeros((len(meta_63), K_DRAWS_63, len(CAMS)))
for i, row in meta_63.iterrows():
    t, X = float(row["EXPTIME"]), float(row["AIRMASS"])
    snr_template[i] = [run_exposure(sim, t, X, "template")[c] for c in CAMS]
    s = run_exposure(sim, t, X, "inject", wl_d, flux_real_63[i]); snr_real[i] = [s[c] for c in CAMS]
    for k in range(K_DRAWS_63):
        s = run_exposure(sim, t, X, "inject", wl_d, flux_gen_63[i, k]); snr_gen[i, k] = [s[c] for c in CAMS]
    if i % 100 == 0: print(f"  {i + 1}/{len(meta_63)} exposures done", flush=True)
print("Injected-sky clipping:", f"{CLIP_STATS['spectra_clipped']} of {CLIP_STATS['spectra']} injected spectra had negative pixels; "
      f"{100 * CLIP_STATS['pixels_clipped'] / max(CLIP_STATS['pixels'], 1):.4f}% of pixels clipped to 0")
print(f"NaN S/N values among desisky draws: {int(np.isnan(snr_gen).sum())}")
np.savez(f"{SCRATCH}/s63_results_loa.npz", snr_template=snr_template, snr_real=snr_real, snr_gen=snr_gen, expid=meta_63.EXPID.to_numpy())

f_template = exposure_time_factor(snr_real, snr_template)
f_gen = exposure_time_factor(snr_real[:, None, :], snr_gen)
f_gen_med = np.nanmedian(f_gen, axis=1)

# ---- Figure 20 ----
def plot_exposure_factor(f_template, f_gen_med, name, pct=(0.5, 99.5)):
    fig, axes = plt.subplots(1, len(CAMS), figsize=(FIG_W, 2.1), sharey=True)
    allf = np.log10(np.concatenate([f_template.ravel(), f_gen_med.ravel()]))
    lo, hi = np.percentile(allf, list(pct)); lo, hi = np.floor(lo * 20) / 20, np.ceil(hi * 20) / 20
    bins = np.linspace(lo, hi, 36); n_out = int(((allf < lo) | (allf > hi)).sum())
    print(f"Histogram range [{lo:.2f}, {hi:.2f}] in log10 f; {n_out} of {allf.size} values fall outside it")
    for j, (ax, cam) in enumerate(zip(axes, CAMS)):
        ax.hist(np.log10(f_template[:, j]), bins=bins, histtype="stepfilled", color=C_SPECSIM, alpha=0.45, label="specsim template")
        ax.hist(np.log10(f_gen_med[:, j]), bins=bins, histtype="step", color=C_GEN, lw=1.6, label="desisky (median of draws)")
        ax.axvline(0, color="k", ls="--", lw=0.8); ax.set_title(f"{cam} camera"); ax.set_xlabel(r"$\log_{10} f$")
    axes[0].set_ylabel("Exposures")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(); save_fig(fig, name); plt.close(fig)
plot_exposure_factor(f_template, f_gen_med, f"fig_63_exposure_factor{SFX}")
print(f"Caption N: {len(meta_63)} dark validation exposures, K={K_DRAWS_63} draws each; {len(meta_63) * (K_DRAWS_63 + 2):,} simulations.")

# ---- Figure 21 ----
def snr_curves(sim, exptime_s, airmass, kind, wl_desi=None, sb_desi=None):
    sim.observation.exposure_time = float(exptime_s) * u.s
    set_sky(sim, kind, wl_desi, sb_desi, airmass); sim.simulate()
    out = {}
    for cam in sim.instrument.cameras:
        tab = sim.camera_output[sim.instrument.cameras.index(cam)]
        out[cam.name] = (tab["wavelength"].quantity.to(u.Angstrom).value,
                         tab["num_source_electrons"][:, 0] / np.sqrt(tab["variance_electrons"][:, 0]))
    return out

def running_median(y, window_bins):
    return pd.Series(y).rolling(window_bins, center=True, min_periods=1).median().to_numpy()

def plot_snr_comparison(curves_t, curves_r, curves_g, f_t, f_g, cams, name, smooth_A=100.0):
    fig, axes = plt.subplots(2, len(cams), figsize=(FIG_W, 3.8), sharex="col", gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0.08})
    stats = {}
    for j, cam in enumerate(cams):
        wl_c, s_r = curves_r[cam]; s_t = curves_t[cam][1]; s_g = np.stack([c[cam][1] for c in curves_g])
        n = int(round(smooth_A / np.median(np.diff(wl_c))))
        ax = axes[0, j]
        ax.plot(wl_c, running_median(s_r, n), color=C_REAL, lw=1.2, label="real sky")
        ax.plot(wl_c, running_median(s_t, n), color=C_SPECSIM, lw=1.2, label="specsim template")
        ax.plot(wl_c, running_median(np.median(s_g, axis=0), n), color=C_GEN, lw=1.2, ls="--", label="desisky median")
        ax.set_title(f"{cam} camera")
        ax = axes[1, j]
        with np.errstate(divide="ignore", invalid="ignore"):
            r_t = s_t / s_r; r_g = s_g / s_r
        ok = np.isfinite(r_t) & (s_r > 0)
        ax.axhline(1.0, color="k", lw=0.8, ls=":")
        p16, p84 = running_median(np.percentile(r_g[:, ok], 16, axis=0), n), running_median(np.percentile(r_g[:, ok], 84, axis=0), n)
        ax.fill_between(wl_c[ok], p16, p84, color=C_GEN, alpha=0.3, lw=0, label="desisky 16–84%")
        rg_med = running_median(np.median(r_g[:, ok], axis=0), n); rt_s = running_median(r_t[ok], n)
        ax.plot(wl_c[ok], rg_med, color=C_GEN, lw=1.2, ls="--"); ax.plot(wl_c[ok], rt_s, color=C_SPECSIM, lw=1.2)
        ax.set_xlabel(r"Wavelength ($\rm\AA$)")
        hw = 0.5 * (p84 - p16)
        stats[cam] = dict(tmpl_median=float(np.median(rt_s)), tmpl_min=float(rt_s.min()), tmpl_min_wl=float(wl_c[ok][np.argmin(rt_s)]),
                          tmpl_max=float(rt_s.max()), tmpl_max_wl=float(wl_c[ok][np.argmax(rt_s)]),
                          gen_median=float(np.median(rg_med)), gen_min=float(rg_med.min()), gen_max=float(rg_med.max()),
                          hw_median=float(np.median(hw)), hw_max=float(hw.max()), hw_max_wl=float(wl_c[ok][np.argmax(hw)]))
    axes[0, 0].set_ylabel("S/N per bin"); axes[1, 0].set_ylabel("S/N / S/N(real)")
    lo = min(ax.get_ylim()[0] for ax in axes[1]); hi = max(ax.get_ylim()[1] for ax in axes[1]); hi += 0.16 * (hi - lo)
    for j, ax in enumerate(axes[1]):
        ax.set_ylim(lo, hi)
        ax.text(0.04, 0.96, rf"$f$ = {f_t[j]:.2f} / {f_g[j]:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=8)
    h0, l0 = axes[0, 0].get_legend_handles_labels(); h1, l1 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(); save_fig(fig, name); plt.close(fig)
    return stats

_lt, _lg = np.log10(f_template), np.log10(f_gen_med)
I_SHOW = int(np.argmin(np.abs(_lt - np.median(_lt, 0)).sum(1) + np.abs(_lg - np.median(_lg, 0)).sum(1)))
row = meta_63.iloc[I_SHOW]; t, X = float(row["EXPTIME"]), float(row["AIRMASS"])
curves_t = snr_curves(sim, t, X, "template")
curves_r = snr_curves(sim, t, X, "inject", wl_d, flux_real_63[I_SHOW])
curves_g = [snr_curves(sim, t, X, "inject", wl_d, flux_gen_63[I_SHOW, k]) for k in range(K_DRAWS_63)]
np.savez(f"{SCRATCH}/s63_curves_loa.npz", **{f"wl_{c}": curves_r[c][0] for c in curves_r}, **{f"real_{c}": curves_r[c][1] for c in curves_r},
         **{f"tmpl_{c}": curves_t[c][1] for c in curves_t}, **{f"gen_{c}": np.stack([g[c][1] for g in curves_g]) for c in curves_r},
         expid=int(row["EXPID"]), exptime=t, airmass=X)
stats = plot_snr_comparison(curves_t, curves_r, curves_g, f_t=f_template[I_SHOW], f_g=f_gen_med[I_SHOW], cams=CAMS, name=f"fig_63_snr_curves{SFX}")
print(f"Fig 21 exposure: row {I_SHOW}, EXPID {int(row['EXPID'])}, NIGHT {int(row['NIGHT'])}, t = {t:.0f} s, airmass = {X:.2f}, OBSALT {row['OBSALT']:.1f}")
print(f"  f template {np.round(f_template[I_SHOW], 3)} / desisky {np.round(f_gen_med[I_SHOW], 3)}; "
      f"percentile rank of this exposure in f_template: {[round(float(np.mean(f_template[:, j] <= f_template[I_SHOW, j])) * 100) for j in range(3)]}")
for cam, s in stats.items():
    print(f"  {cam}: template ratio median {s['tmpl_median']:.3f}, min {s['tmpl_min']:.3f} @ {s['tmpl_min_wl']:.0f} A, max {s['tmpl_max']:.3f} @ {s['tmpl_max_wl']:.0f} A | "
          f"desisky median {s['gen_median']:.3f} (range {s['gen_min']:.3f}-{s['gen_max']:.3f}), band half-width median {100 * s['hw_median']:.1f}%, max {100 * s['hw_max']:.1f}% @ {s['hw_max_wl']:.0f} A")

# ---- Section 6.3 text numbers ----
rows = []
for j, cam in enumerate(CAMS):
    ft, fg = f_template[:, j], f_gen_med[:, j]
    lo16 = np.nanpercentile(snr_gen[:, :, j], 16, axis=1); hi84 = np.nanpercentile(snr_gen[:, :, j], 84, axis=1)
    lo2 = np.nanpercentile(snr_gen[:, :, j], 2.5, axis=1); hi97 = np.nanpercentile(snr_gen[:, :, j], 97.5, axis=1)
    rows.append(dict(camera=cam, template_median=np.median(ft), template_p16=np.percentile(ft, 16), template_p84=np.percentile(ft, 84),
                     template_gt1=np.mean(ft > 1), template_off20=np.mean(np.abs(np.log10(ft)) > np.log10(1.2)),
                     desisky_median=np.median(fg), desisky_p16=np.percentile(fg, 16), desisky_p84=np.percentile(fg, 84),
                     desisky_gt1=np.mean(fg > 1), desisky_off20=np.mean(np.abs(np.log10(fg)) > np.log10(1.2)),
                     width_ratio=(np.percentile(fg, 84) - np.percentile(fg, 16)) / (np.percentile(ft, 84) - np.percentile(ft, 16)),
                     cov68=np.mean((snr_real[:, j] >= lo16) & (snr_real[:, j] <= hi84)), cov68_exp=expected_coverage(K_DRAWS_63, 0.68),
                     cov95=np.mean((snr_real[:, j] >= lo2) & (snr_real[:, j] <= hi97)), cov95_exp=expected_coverage(K_DRAWS_63, 0.95)))
tab = pd.DataFrame(rows).set_index("camera")
with pd.option_context("display.width", 250): print(tab.round(3).to_string())
for cam, r in tab.iterrows():
    print(f"  {cam}: template f = {r.template_median:.2f}+{r.template_p84 - r.template_median:.2f}-{r.template_median - r.template_p16:.2f} "
          f"(f>1 in {100 * r.template_gt1:.0f}%, off>20% {100 * r.template_off20:.1f}%); desisky f = {r.desisky_median:.2f}+{r.desisky_p84 - r.desisky_median:.2f}-"
          f"{r.desisky_median - r.desisky_p16:.2f} (f>1 in {100 * r.desisky_gt1:.0f}%, off>20% {100 * r.desisky_off20:.1f}%); width ratio {r.width_ratio:.2f}; "
          f"cov68 {100 * r.cov68:.0f}% (exp {100 * r.cov68_exp:.0f}%), cov95 {100 * r.cov95:.0f}% (exp {100 * r.cov95_exp:.0f}%)")
print("DONE sec6")
