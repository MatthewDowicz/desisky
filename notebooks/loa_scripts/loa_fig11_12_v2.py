# Figures 11-12 (v2): representative held-out dark exposure chosen with typical conditioning
# (every conditioning variable inside the central 90% of the dark training distribution) and
# broadband magnitudes closest to the validation medians; annotations use the real broadband
# magnitudes and continuum-subtracted integrated line intensities, as the captions state.
import sys; sys.path.insert(0, '/tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad')
from loa_common import *
from speclite.filters import load_filter

SEED_ONE, K_ONE, NUM_STEPS, COND_PCT = 2026, 100, 50, (1, 99)
meta_dv, flux_dv, cond_dv, n_train = regime_split("dark")
mags_real = np.load(f"{SCRATCH}/fig13_15_loa.npz")["mags_real"]
assert (np.load(f"{SCRATCH}/fig13_15_loa.npz")["expid"] == meta_dv.EXPID.to_numpy()).all()

# Representative = typical conditioning (inside the central 98% of the dark training distribution for
# every variable, which removes unphysical GFA transparencies) AND model behaviour closest to the
# sample: the exposure whose 100-draw ensemble-median offsets in the ten observables (V, g, r, z,
# six airglow intensities) are jointly closest to the population medians of those offsets, each
# normalised by the population 16-84% half-width. Same rule as the Section 6 S/N example.
cols = CONDITIONING_COLS["dark"]
sub = meta_train[VARIANT_FILTERS["dark"](meta_train)]
lo, hi = np.nanpercentile(sub[cols].to_numpy(float), COND_PCT, axis=0)
typical = ((cond_dv >= lo) & (cond_dv <= hi)).all(axis=1)
p = np.load(f"{SCRATCH}/pit_loa.npz")
dflux = 100 * (10 ** (-0.4 * (np.median(p["draws_dark"], axis=1) - p["obs_dark"])) - 1)       # (849, 4) flux %
dline = 100 * (np.median(p["drawsl_dark"], axis=1) / p["obsl_dark"] - 1)                      # (849, 6) %
D = np.column_stack([dflux, dline])
med = np.nanmedian(D, axis=0); hw = 0.5 * (np.nanpercentile(D, 84, axis=0) - np.nanpercentile(D, 16, axis=0))
score = np.nansum(np.abs((D - med) / hw), axis=1); score[~typical | ~np.isfinite(D).all(1)] = np.inf
i_one = int(np.argmin(score)); row = meta_dv.iloc[i_one]
print(f"{typical.sum()} of {len(meta_dv)} held-out exposures have all conditioning inside the central {COND_PCT[1]-COND_PCT[0]}%")
print("population median offsets (%):", np.round(med, 1), " half-widths:", np.round(hw, 1))
print(f"Representative exposure: val row {i_one}, EXPID {int(row.EXPID)}, NIGHT {int(row.NIGHT)}, OBSALT {row.OBSALT:.1f}, "
      f"TRANSP {row.TRANSPARENCY_GFA:.2f}, EXPTIME {row.EXPTIME:.0f}, mags {np.round(mags_real[i_one], 2)}, score {score[i_one]:.2f} "
      f"(population median score {np.median(score[np.isfinite(score)]):.2f}); PIT-ensemble offsets {np.round(D[i_one], 1)}")
for c, v in zip(cols, cond_dv[i_one]): print(f"   {c:17s} {v:9.2f}  dark pct rank {100 * np.mean(sub[c] <= v):5.1f}")

sampler = loa_sampler("dark", NUM_STEPS)
flux_one = sample_batched(sampler, np.repeat(cond_dv[i_one:i_one + 1], K_ONE, axis=0), SEED_ONE)
np.savez(f"{SCRATCH}/fig11_12_v2_loa.npz", flux_one=flux_one, real=flux_dv[i_one], expid=int(row.EXPID))

# Caption-consistent offsets: broadband from magnitudes, lines from integrated intensities.
m_real = compute_broadband_mags(wl, flux_dv[i_one][None])[0]; m_gen = compute_broadband_mags(wl, flux_one)
bb_pct = {b: 100 * (10 ** (-0.4 * (np.nanmedian(m_gen[:, j]) - m_real[j])) - 1) for j, b in enumerate(BANDS)}
l_real = measure_airglow_intensities(wl, flux_dv[i_one][None]); l_gen = measure_airglow_intensities(wl, flux_one)
ln_pct = {k: 100 * (np.nanmedian(l_gen[k]) / float(l_real[k].iloc[0]) - 1) for k in LINE_KEYS}
cov = {b: (np.percentile(m_gen[:, j], 16) <= m_real[j] <= np.percentile(m_gen[:, j], 84)) for j, b in enumerate(BANDS)}
print("Fig 11 broadband: ensemble-median mag - observed, flux %:", {b: round(v, 1) for b, v in bb_pct.items()}, "inside 16-84%:", cov)
print("Fig 12 lines: ensemble-median intensity vs observed, %:", {k: round(v, 1) for k, v in ln_pct.items()})
print("   observed intensities:", {k: round(float(l_real[k].iloc[0]), 2) for k in LINE_KEYS})

AIRGLOW_WINDOWS = [("[O I] 5577", 5565, 5595, "#FFD700", "OI 5577"), ("[N I] 5200", 5190, 5215, "#90EE90", "NI 5200"),
                   ("Na I D", 5875, 5910, "#87CEEB", "Na I D"), ("[O I] 6300+6364", 6290, 6380, "#DDA0DD", "OI doublet"),
                   ("OH", 7500, 7700, "#FFA07A", "OH"), (r"O$_2$(0–1)", 8590, 8730, "#76527B", "O2(0-1)")]
BB_WINDOWS = []
for label, fname, color in [("V", "bessell-V", "#FFD700"), ("g", "decam2014-g", "#90EE90"),
                            ("r", "decam2014-r", "#FFA07A"), ("z", "decam2014-z", "#87CEEB")]:
    f = load_filter(fname); wf, resp = np.asarray(f.wavelength), np.asarray(f.response)
    inb = wf[resp >= 0.1 * resp.max()]
    BB_WINDOWS.append((f"${label}$", float(inb.min()), float(inb.max()), color, label))

def ensemble_figure(real, gen, zooms, grid, name, pct):
    if grid == "2x3":
        fig = plt.figure(figsize=(FIG_W, 0.75 * FIG_W))
        gs = fig.add_gridspec(3, 6, hspace=0.5, wspace=0.45, height_ratios=[1.25, 1, 1])
        pos = [(1, 0, 2), (1, 2, 4), (1, 4, 6), (2, 0, 2), (2, 2, 4), (2, 4, 6)]
    else:
        fig = plt.figure(figsize=(FIG_W, 0.72 * FIG_W))
        gs = fig.add_gridspec(3, 2, hspace=0.5, wspace=0.2, height_ratios=[1.25, 1, 1])
        pos = [(1, 0, 1), (1, 1, 2), (2, 0, 1), (2, 1, 2)]
    ax = fig.add_subplot(gs[0, :])
    for k in range(len(gen)): ax.plot(wl, gen[k], color=C_GEN, alpha=0.12, lw=0.35, zorder=1)
    ax.plot(wl, real, color=C_REAL, lw=0.6, zorder=3)
    for _, lo, hi, c, _ in zooms: ax.axvspan(lo, hi, color=c, alpha=0.2, lw=0)
    ax.set(yscale="log", ylim=(1e-1, 1e2), xlim=(wl.min(), wl.max()))
    ax.set_xlabel(r"Wavelength ($\rm\AA$)"); ax.set_ylabel(FLUX_UNIT, fontsize=7.5)
    ax.text(0.01, 0.95, "(a)", transform=ax.transAxes, ha="left", va="top", fontsize=8)
    ax.legend(handles=[Line2D([], [], color=C_REAL, lw=1.2, label="DESI (validation)"),
                       Line2D([], [], color=C_GEN, lw=1.2, label=f"desisky LDM ({len(gen)} draws)")],
              loc="upper left", bbox_to_anchor=(0.04, 1.0), frameon=True, framealpha=1.0, edgecolor="0.8")
    for n, (p, (label, lo, hi, c, key)) in enumerate(zip(pos, zooms)):
        ax = fig.add_subplot(gs[p[0], p[1]:p[2]]); w = (wl >= lo) & (wl <= hi)
        ax.axvspan(lo, hi, color=c, alpha=0.12, lw=0)
        for k in range(len(gen)): ax.plot(wl[w], gen[k, w], color=C_GEN, alpha=0.12, lw=0.35, zorder=1)
        ax.plot(wl[w], real[w], color=C_REAL, lw=0.6, zorder=3)
        ax.set(yscale="log", ylim=(1e-1, 1e2), xlim=(lo, hi)); ax.set_title(label, pad=3)
        ax.text(0.97, 0.94, rf"$\Delta$ = {pct[key]:+.1f}%", transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1.5))
        ax.text(0.02, 0.94, f"({'bcdefg'[n]})", transform=ax.transAxes, ha="left", va="top", fontsize=8)
        ax.set_xlabel(r"Wavelength ($\rm\AA$)", fontsize=8)
        if p[1] == 0: ax.set_ylabel(FLUX_UNIT, fontsize=7)
        else: ax.tick_params(labelleft=False)
    save_fig(fig, name); plt.close(fig)

ensemble_figure(flux_dv[i_one], flux_one, BB_WINDOWS, "2x2", f"fig_ldm_dark_ensemble_broadband_v2{SFX}", bb_pct)
ensemble_figure(flux_dv[i_one], flux_one, AIRGLOW_WINDOWS, "2x3", f"fig_ldm_dark_ensemble_airglow_v2{SFX}", ln_pct)
print("DONE fig11-12 v2")
