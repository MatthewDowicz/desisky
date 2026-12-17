# Figures 3-5 (data section) on the Loa training set: regime scatter, broadband and airglow
# histograms. Same code as desi_data_pres.ipynb cells 7, 9, 10 with the paper's regime cuts.
import sys; sys.path.insert(0, '/tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad')
from loa_common import *
from desisky.data import AIRGLOW_CDF_NAMES

meta, flux = meta_train, flux_train
dark_mask, moon_mask, twilight_mask = (VARIANT_FILTERS[k](meta) for k in ("dark", "moon", "twilight"))
other_mask = ~(dark_mask | moon_mask | twilight_mask)
assert (dark_mask.astype(int) + moon_mask.astype(int) + twilight_mask.astype(int)).max() == 1
n_total, n_dark, n_moon, n_twi, n_other = len(meta), dark_mask.sum(), moon_mask.sum(), twilight_mask.sum(), other_mask.sum()
print(f"Total {n_total:,}: dark {n_dark:,}, moon {n_moon:,}, twilight {n_twi:,}, other {n_other:,}; nights {meta.NIGHT.min()}-{meta.NIGHT.max()}")

# ---- Figure 3: SUNALT vs MOONALT ----
regimes = [("other", other_mask, "#b0b0b0", 0.35, 1), ("dark", dark_mask, "#0072B2", 0.55, 2),
           ("twilight", twilight_mask, "#009E73", 0.75, 3), ("moon", moon_mask, "#D55E00", 0.75, 4)]
def moonfrac_to_size(mf):
    return 6.0 + 29.0 * np.clip(mf.values.astype(float), 0.0, 1.0)
fig, ax = plt.subplots(figsize=(9, 7))
for label, mask, color, alpha, zorder in regimes:
    ax.scatter(meta.loc[mask, "SUNALT"], meta.loc[mask, "MOONALT"], s=moonfrac_to_size(meta.loc[mask, "MOONFRAC"]),
               c=color, alpha=alpha, zorder=zorder, edgecolors="none", label=label.capitalize())
ax.axvline(-20, color="k", ls="--", lw=0.9, alpha=0.5)
ax.axhline(-5, color="k", ls="--", lw=0.9, alpha=0.5)
ax.axhline(5, color="k", ls="--", lw=0.9, alpha=0.5)
ax.text(-18, -3, "MOONALT = −5°", fontsize=9, color="k", alpha=0.8, va="bottom")
ax.text(-18, 7, "MOONALT = +5°", fontsize=9, color="k", alpha=0.8, va="bottom")
ax.text(-19.5, 80, "SUNALT = −20°", fontsize=9, color="k", alpha=0.8, rotation=90, va="top")
ax.set_xlabel("SUNALT (°)", fontsize=13); ax.set_ylabel("MOONALT (°)", fontsize=13)
ax.grid(alpha=0.25); ax.tick_params(labelsize=11)
regime_handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=c, markeredgecolor="none",
                         markersize=9, label=lbl.capitalize()) for lbl, m, c, _, _ in regimes]
legend_regime = ax.legend(handles=regime_handles, title="Sky regime", loc="upper left", fontsize=10,
                          title_fontsize=11, framealpha=1.0)
ax.add_artist(legend_regime)
size_handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor="#555555", markeredgecolor="none",
                       markersize=np.sqrt(6.0 + 29.0 * mf), label=f"MOONFRAC = {mf:.1f}") for mf in (0.1, 0.5, 1.0)]
ax.legend(handles=size_handles, title="Point size", loc="lower left", fontsize=10, title_fontsize=11, framealpha=1.0)
plt.tight_layout()
save_fig(fig, f"fig_data_sunalt_moonalt{SFX}"); plt.close(fig)

# ---- Figure 5: airglow histograms (2x3) ----
wavelength = wl
def _airglow_for(mask, label):
    idx = np.flatnonzero(mask.values)
    print(f"  airglow intensities for {len(idx):,} {label} spectra...", flush=True)
    return measure_airglow_intensities(wavelength, np.asarray(flux[idx]))
airglow_by_regime = {"dark": _airglow_for(dark_mask, "dark"), "moon": _airglow_for(moon_mask, "moon"),
                     "twilight": _airglow_for(twilight_mask, "twilight")}
line_names = AIRGLOW_CDF_NAMES
REGIME_COUNTS = {"dark": int(n_dark), "moon": int(n_moon), "twilight": int(n_twi)}
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, name in zip(axes.ravel(), line_names):
    all_vals = np.concatenate([airglow_by_regime[r][name].to_numpy() for r in REGIME_COLORS])
    all_vals = all_vals[np.isfinite(all_vals)]
    lo, hi = np.percentile(all_vals, [0.5, 99.5]); bins = np.linspace(lo, hi, 40)
    for regime, color in REGIME_COLORS.items():
        vals = airglow_by_regime[regime][name].to_numpy(); vals = vals[np.isfinite(vals)]
        ax.hist(vals, bins=bins, histtype="step", color=color, lw=1.6, density=True)
    ax.set_title(name, fontsize=13); ax.grid(alpha=0.3); ax.tick_params(labelsize=10)
for ax in axes[:, 0]: ax.set_ylabel("Density", fontsize=11)
fig.supxlabel(r"Intensity ($10^{-17}$ erg s$^{-1}$ cm$^{-2}$)", fontsize=12)
handles = [Line2D([0], [0], color=c, lw=2.5, label=r.capitalize()) for r, c in REGIME_COLORS.items()]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 1.0))
plt.tight_layout(rect=[0, 0.02, 1, 0.94])
save_fig(fig, f"fig_data_airglow_hist{SFX}"); plt.close(fig)
print("Airglow medians per regime:")
for name in line_names:
    print(f"  {name:12s} " + "  ".join(f"{r}={np.nanmedian(airglow_by_regime[r][name]):.3g}" for r in REGIME_COLORS))

# ---- Figure 4: broadband histograms (2x2) ----
broadband_cols = [("V", "SKY_MAG_V_SPEC"), ("g", "SKY_MAG_G_SPEC"), ("r", "SKY_MAG_R_SPEC"), ("z", "SKY_MAG_Z_SPEC")]
REGIME_MASKS = {"dark": dark_mask, "moon": moon_mask, "twilight": twilight_mask}
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, (band, col) in zip(axes.ravel(), broadband_cols):
    all_vals = np.concatenate([meta.loc[REGIME_MASKS[r], col].to_numpy() for r in REGIME_COLORS])
    all_vals = all_vals[np.isfinite(all_vals)]
    lo, hi = np.percentile(all_vals, [0.5, 99.5]); bins = np.linspace(lo, hi, 40)
    for regime, color in REGIME_COLORS.items():
        vals = meta.loc[REGIME_MASKS[regime], col].to_numpy(); vals = vals[np.isfinite(vals)]
        ax.hist(vals, bins=bins, histtype="step", color=color, lw=1.6, density=True)
    ax.set_title(f"{band}-band", fontsize=13); ax.grid(alpha=0.3); ax.tick_params(labelsize=10); ax.invert_xaxis()
for ax in axes[:, 0]: ax.set_ylabel("Density", fontsize=11)
fig.supxlabel(r"Sky surface brightness (mag arcsec$^{-2}$)", fontsize=12)
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 1.0))
plt.tight_layout(rect=[0, 0.02, 1, 0.94])
save_fig(fig, f"fig_data_broadband_hist{SFX}"); plt.close(fig)
print("Median sky magnitudes per regime:")
for band, col in broadband_cols:
    print(f"  {band}: " + "   ".join(f"{r}={np.nanmedian(meta.loc[m, col]):.2f}" for r, m in REGIME_MASKS.items()))
print(f"Caption N: total {n_total:,}, dark {n_dark:,}, moon {n_moon:,}, twilight {n_twi:,}, other {n_other:,}")
print("DONE fig3-5")
