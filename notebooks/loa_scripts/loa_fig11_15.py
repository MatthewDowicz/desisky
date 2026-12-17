# Figures 11-15 with the Loa checkpoints: population-level broadband + airglow statistics
# (one draw per held-out dark exposure) and a single-exposure conditional ensemble (100 draws).
import sys; sys.path.insert(0, '/tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad')
from loa_common import *
from scipy.stats import wasserstein_distance
from speclite.filters import load_filter

SEED_POP, SEED_ONE, K_ONE, NUM_STEPS = 42, 2026, 100, 50
meta_dv, flux_dv, cond_dv, n_train = regime_split("dark")
N = len(meta_dv)
print(f"dark: {n_train} train / {N} held-out exposures, nights {meta_dv.NIGHT.min()}-{meta_dv.NIGHT.max()}")
sampler = loa_sampler("dark", NUM_STEPS)

# ---- population: one draw per exposure (guidance 1.0: we test the conditional distribution) ----
flux_gen = sample_batched(sampler, cond_dv, SEED_POP)
mags_real, mags_gen = compute_broadband_mags(wl, flux_dv), compute_broadband_mags(wl, flux_gen)
ag_real, ag_gen = measure_airglow_intensities(wl, flux_dv), measure_airglow_intensities(wl, flux_gen)
np.savez(f"{SCRATCH}/fig13_15_loa.npz", mags_real=mags_real, mags_gen=mags_gen,
         ag_real=ag_real[LINE_KEYS].to_numpy(), ag_gen=ag_gen[LINE_KEYS].to_numpy(),
         expid=meta_dv.EXPID.to_numpy())

# Figure 13: broadband histograms
fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 0.72 * FIG_W))
emd_bb = {}
for ax, (j, band) in zip(axes.ravel(), enumerate(BANDS)):
    real, gen = mags_real[:, j], mags_gen[:, j]
    real, gen = real[np.isfinite(real)], gen[np.isfinite(gen)]
    lo, hi = np.percentile(np.concatenate([real, gen]), [0.5, 99.5])
    bins = np.linspace(lo, hi, 35)
    ax.hist(real, bins=bins, histtype="stepfilled", color=C_REAL, alpha=0.35, density=True,
            edgecolor=C_REAL, lw=0.8, label="DESI (validation)")
    ax.hist(gen, bins=bins, histtype="step", color=C_GEN, density=True, lw=1.4, label="desisky LDM")
    emd_bb[band] = wasserstein_distance(real, gen)
    ax.text(0.03, 0.93, f"${band}$ band", transform=ax.transAxes, ha="left", va="top")
    ax.text(0.97, 0.93, f"EMD = {emd_bb[band]:.3f} mag", transform=ax.transAxes, ha="right", va="top", fontsize=8)
    ax.invert_xaxis()
    ax.xaxis.set_minor_locator(AutoMinorLocator()); ax.yaxis.set_minor_locator(AutoMinorLocator())
for ax in axes[:, 0]: ax.set_ylabel("Density")
for ax in axes[1, :]: ax.set_xlabel(r"Sky surface brightness (mag arcsec$^{-2}$)")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 1.0))
fig.subplots_adjust(hspace=0.25, wspace=0.2, top=0.93)
save_fig(fig, f"fig_ldm_dark_broadband_stats{SFX}"); plt.close(fig)
print("Fig 13 EMD (mag):", {k: round(v, 3) for k, v in emd_bb.items()})

# Figure 14: airglow intensity histograms
AIRGLOW_ZOOMS = {
    "OI 5577":    {"zoom": (5565, 5595), "bands": [(5574, 5585)]},
    "Na I D":     {"zoom": (5875, 5920), "bands": [(5885, 5902)]},
    "OI doublet": {"zoom": (6285, 6385), "bands": [(6297, 6305), (6362, 6370)]},
    "OH":         {"zoom": (6800, 7100), "bands": [(6810, 7060)]},
    "O2(0-1)":    {"zoom": (8580, 8740), "bands": [(8605, 8716)]},
    "NI 5200":    {"zoom": (5190, 5215), "bands": [(5197, 5206)]},
}
fig, axes = plt.subplots(2, 3, figsize=(FIG_W, 0.55 * FIG_W))
emd_ag = []
for ax, name, label in zip(axes.ravel(), LINE_KEYS, LINE_SHORT):
    real, gen = ag_real[name].to_numpy(), ag_gen[name].to_numpy()
    real, gen = real[np.isfinite(real)], gen[np.isfinite(gen)]
    lo, hi = np.percentile(np.concatenate([real, gen]), [0.5, 99.5])
    bins = np.linspace(lo, hi, 35)
    ax.hist(real, bins=bins, histtype="stepfilled", color=C_REAL, alpha=0.35, density=True,
            edgecolor=C_REAL, lw=0.8, label="DESI (validation)")
    ax.hist(gen, bins=bins, histtype="step", color=C_GEN, density=True, lw=1.4, label="desisky LDM")
    emd = wasserstein_distance(real, gen); med = float(np.median(real))
    emd_ag.append((label, emd, med, 100 * emd / med))
    ax.set_title(label, pad=3)
    ax.text(0.97, 0.93, f"EMD = {emd:.3g}", transform=ax.transAxes, ha="right", va="top", fontsize=8)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.xaxis.set_minor_locator(AutoMinorLocator()); ax.yaxis.set_minor_locator(AutoMinorLocator())
for ax in axes[:, 0]: ax.set_ylabel("Density")
fig.supxlabel(r"Intensity ($10^{-17}$ erg s$^{-1}$ cm$^{-2}$)", fontsize=9)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 1.02))
fig.subplots_adjust(hspace=0.35, wspace=0.3, top=0.9, bottom=0.14)
save_fig(fig, f"fig_ldm_dark_airglow_stats{SFX}"); plt.close(fig)
print("Fig 14 EMD (feature, EMD, real median, EMD/median %):")
for r in emd_ag: print(f"   {r[0]:18s} {r[1]:8.3g} {r[2]:9.4g} {r[3]:6.1f}%")

# Figure 15: median profiles with 16-84% bands
fig, axes = plt.subplots(2, 3, figsize=(FIG_W, 0.55 * FIG_W))
for ax, name, label in zip(axes.ravel(), LINE_KEYS, LINE_SHORT):
    zlo, zhi = AIRGLOW_ZOOMS[name]["zoom"]
    w = (wl >= zlo) & (wl <= zhi)
    r16, r50, r84 = np.percentile(flux_dv[:, w], [16, 50, 84], axis=0)
    g16, g50, g84 = np.percentile(flux_gen[:, w], [16, 50, 84], axis=0)
    for b_lo, b_hi in AIRGLOW_ZOOMS[name]["bands"]:
        ax.axvspan(b_lo, b_hi, color="#0072B2", alpha=0.12, lw=0)
    ax.fill_between(wl[w], r16, r84, color=C_REAL, alpha=0.25, lw=0)
    ax.fill_between(wl[w], g16, g84, color=C_GEN, alpha=0.25, lw=0)
    ax.plot(wl[w], r50, color=C_REAL, lw=1.0)
    ax.plot(wl[w], g50, color=C_GEN, lw=1.0, ls=DASH)
    ax.set_title(label, pad=3); ax.set_xlim(zlo, zhi)
    ax.xaxis.set_minor_locator(AutoMinorLocator()); ax.yaxis.set_minor_locator(AutoMinorLocator())
for ax in axes[:, 0]: ax.set_ylabel(FLUX_UNIT, fontsize=7.5)
fig.supxlabel(r"Wavelength ($\rm\AA$)", fontsize=9)
handles = [Line2D([], [], color=C_REAL, lw=1.0, label="DESI median"),
           Patch(facecolor=C_REAL, alpha=0.25, label="DESI 16–84%"),
           Line2D([], [], color=C_GEN, lw=1.0, ls=DASH, label="desisky median"),
           Patch(facecolor=C_GEN, alpha=0.25, label="desisky 16–84%")]
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.subplots_adjust(hspace=0.35, wspace=0.32, top=0.9, bottom=0.14)
save_fig(fig, f"fig_ldm_dark_airglow_profiles{SFX}"); plt.close(fig)

# ---- single exposure: representative = real broadband mags closest to the validation medians ----
z = (mags_real - np.nanmedian(mags_real, axis=0)) / np.nanstd(mags_real, axis=0)
i_one = int(np.nanargmin(np.nansum(z ** 2, axis=1)))
row = meta_dv.iloc[i_one]
print(f"Representative exposure: val row {i_one}, EXPID {int(row.EXPID)}, NIGHT {int(row.NIGHT)}, "
      f"OBSALT {row.OBSALT:.1f}, mags {np.round(mags_real[i_one], 2)}")
flux_one = sample_batched(sampler, np.repeat(cond_dv[i_one:i_one + 1], K_ONE, axis=0), SEED_ONE)
np.savez(f"{SCRATCH}/fig11_12_loa.npz", flux_one=flux_one, real=flux_dv[i_one], expid=int(row.EXPID))

AIRGLOW_WINDOWS = [("[O I] 5577", 5565, 5595, "#FFD700"), ("[N I] 5200", 5190, 5215, "#90EE90"),
                   ("Na I D", 5875, 5910, "#87CEEB"), ("[O I] 6300+6364", 6290, 6380, "#DDA0DD"),
                   ("OH", 7500, 7700, "#FFA07A"), (r"O$_2$(0–1)", 8590, 8730, "#76527B")]
BB_WINDOWS = []
for label, fname, color in [("V", "bessell-V", "#FFD700"), ("g", "decam2014-g", "#90EE90"),
                            ("r", "decam2014-r", "#FFA07A"), ("z", "decam2014-z", "#87CEEB")]:
    f = load_filter(fname); wf, resp = np.asarray(f.wavelength), np.asarray(f.response)
    inb = wf[resp >= 0.1 * resp.max()]
    BB_WINDOWS.append((f"${label}$", float(inb.min()), float(inb.max()), color))

def ensemble_figure(real, gen, zooms, grid, name):
    if grid == "2x3":
        fig = plt.figure(figsize=(FIG_W, 0.75 * FIG_W))
        gs = fig.add_gridspec(3, 6, hspace=0.5, wspace=0.45, height_ratios=[1.25, 1, 1])
        pos = [(1, 0, 2), (1, 2, 4), (1, 4, 6), (2, 0, 2), (2, 2, 4), (2, 4, 6)]
    else:
        fig = plt.figure(figsize=(FIG_W, 0.72 * FIG_W))
        gs = fig.add_gridspec(3, 2, hspace=0.5, wspace=0.2, height_ratios=[1.25, 1, 1])
        pos = [(1, 0, 1), (1, 1, 2), (2, 0, 1), (2, 1, 2)]
    ax = fig.add_subplot(gs[0, :])
    for k in range(len(gen)):
        ax.plot(wl, gen[k], color=C_GEN, alpha=0.12, lw=0.35, zorder=1)
    ax.plot(wl, real, color=C_REAL, lw=0.6, zorder=3)
    for _, lo, hi, c in zooms:
        ax.axvspan(lo, hi, color=c, alpha=0.2, lw=0)
    ax.set(yscale="log", ylim=(1e-1, 1e2), xlim=(wl.min(), wl.max()))
    ax.set_xlabel(r"Wavelength ($\rm\AA$)"); ax.set_ylabel(FLUX_UNIT, fontsize=7.5)
    ax.text(0.01, 0.95, "(a)", transform=ax.transAxes, ha="left", va="top", fontsize=8)
    ax.legend(handles=[Line2D([], [], color=C_REAL, lw=1.2, label="DESI (validation)"),
                       Line2D([], [], color=C_GEN, lw=1.2, label=f"desisky LDM ({len(gen)} draws)")],
              loc="upper left", bbox_to_anchor=(0.04, 1.0), frameon=True, framealpha=1.0, edgecolor="0.8")
    offsets = []
    for n, (p, (label, lo, hi, c)) in enumerate(zip(pos, zooms)):
        ax = fig.add_subplot(gs[p[0], p[1]:p[2]])
        w = (wl >= lo) & (wl <= hi)
        ax.axvspan(lo, hi, color=c, alpha=0.12, lw=0)
        for k in range(len(gen)):
            ax.plot(wl[w], gen[k, w], color=C_GEN, alpha=0.12, lw=0.35, zorder=1)
        ax.plot(wl[w], real[w], color=C_REAL, lw=0.6, zorder=3)
        ax.set(yscale="log", ylim=(1e-1, 1e2), xlim=(lo, hi))
        gm, rm = float(np.median(gen[:, w])), float(np.median(real[w]))
        pct = 100 * (gm - rm) / rm; offsets.append((label, rm, gm, pct))
        ax.set_title(label, pad=3)
        ax.text(0.97, 0.94, rf"$\Delta$ = {pct:+.1f}%", transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1.5))
        ax.text(0.02, 0.94, f"({'bcdefg'[n]})", transform=ax.transAxes, ha="left", va="top", fontsize=8)
        ax.set_xlabel(r"Wavelength ($\rm\AA$)", fontsize=8)
        if p[1] == 0: ax.set_ylabel(FLUX_UNIT, fontsize=7)
        else: ax.tick_params(labelleft=False)
    save_fig(fig, name); plt.close(fig)
    return offsets

for label, rm, gm, pct in ensemble_figure(flux_dv[i_one], flux_one, BB_WINDOWS, "2x2", f"fig_ldm_dark_ensemble_broadband{SFX}"):
    print(f"Fig 11 {label:16s} real={rm:7.3f} gen={gm:7.3f} delta={pct:+6.1f}%")
for label, rm, gm, pct in ensemble_figure(flux_dv[i_one], flux_one, AIRGLOW_WINDOWS, "2x3", f"fig_ldm_dark_ensemble_airglow{SFX}"):
    print(f"Fig 12 {label:16s} real={rm:7.3f} gen={gm:7.3f} delta={pct:+6.1f}%")
print("DONE fig11-15")
