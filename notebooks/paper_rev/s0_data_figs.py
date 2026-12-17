# Data figures: Fig. 1 (regime selection) and Fig. 2 (observed distributions of g, z, summed OH and
# [O I] 6300+6364 by regime).
# All marks are DESI observations, so colour encodes regime (with a line-style cue for grayscale).
from rev_common import *
m = meta_train

# ---- ten observables for the full working sample (cached; reused by Fig. 2 and the KS91 comparison) ----
OBS_ALL = f"{CACHE}/obs_features_all.npz"
if not os.path.exists(OBS_ALL):
    F = np.concatenate([features(np.asarray(flux_train[i:i + 2000], dtype=np.float32)) for i in range(0, len(m), 2000)])
    np.savez(OBS_ALL, expid=m.EXPID.to_numpy(), feats=F, keys=np.array(FEAT_KEYS))
F = np.load(OBS_ALL)["feats"]; assert len(F) == len(m)
print("synthetic photometry (this work's routine) minus catalogued metadata columns, max |diff| in mag: " +
      ", ".join(f"{b} {np.nanmax(np.abs(F[:, FI[b]] - m[b].to_numpy())):.4f}" for b in BANDS))
print("non-finite measurements per observable: " + ", ".join(f"{k} {int((~np.isfinite(F[:, FI[k]])).sum())}" for k in FEAT_KEYS))
N_REG = {k: int((REGIME_OF == k).sum()) for k in REGIMES + ["unassigned"]}

# ---- Fig. 1: regime selection in (Sun altitude, Moon altitude) -----------------------------
fig, ax = plt.subplots(figsize=(FIG_W, 0.66 * FIG_W))
for k, c, a, s, z in (("unassigned", C_UNASSIGNED, 0.55, 2.2, 1), ("dark", REGIME_COLORS["dark"], 0.45, 2.2, 2),
                      ("moon", REGIME_COLORS["moon"], 0.6, 2.2, 3), ("twilight", REGIME_COLORS["twilight"], 0.8, 3.0, 4)):
    sel = REGIME_OF == k
    ax.scatter(m.SUNALT[sel], m.MOONALT[sel], s=s, color=c, alpha=a, lw=0, zorder=z, rasterized=True)
ax.axvline(-20, color=C_GUIDE, lw=0.7, ls=DASH, zorder=5)
for y in (-5, 5): ax.axhline(y, color=C_GUIDE, lw=0.7, ls=DASH, zorder=5)
ax.set_xlim(m.SUNALT.min() - 2, 5); ax.set_ylim(-92, 92)
box = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85)
ax.text(-18.6, 88, "Sun altitude $=-20°$", rotation=90, ha="left", va="top", fontsize=6.5, color="0.25", zorder=6)
ax.text(4.2, 6.5, "Moon altitude $=+5°$", ha="right", va="bottom", fontsize=6.5, color="0.25", zorder=6)
ax.text(4.2, -6.5, "$-5°$", ha="right", va="top", fontsize=6.5, color="0.25", zorder=6)
xl = ax.get_xlim()[0] + 1.5
ax.text(xl, 86, "Moon: Sun alt. $<-20°$, Moon alt. $>5°$,\nilluminated fraction $>0.5$, Moon separation $\\leq 90°$",
        ha="left", va="top", fontsize=6.8, color="0.1", bbox=box, zorder=7, linespacing=1.35)
ax.text(xl, -86, "Dark: Sun alt. $<-20°$, Moon alt. $<-5°$", ha="left", va="bottom", fontsize=6.8, color="0.1", bbox=box, zorder=7)
ax.text(-19.2, -86, "Twilight: Sun alt. $>-20°$,\nMoon alt. $\\leq-5°$,\nSun separation $\\leq 110°$", ha="left", va="bottom",
        fontsize=6.8, color="0.1", bbox=box, zorder=7, linespacing=1.35)
handles = [Line2D([0], [0], marker="o", ls="none", ms=4.5, mfc=REGIME_COLORS[k] if k in REGIME_COLORS else C_UNASSIGNED, mec="none",
                  label=f"{REGIME_LABEL.get(k, 'Unassigned')} ({N_REG[k]:,})") for k in REGIMES + ["unassigned"]]
ax.legend(handles=handles, loc="center left", bbox_to_anchor=(0.012, 0.5), handletextpad=0.2, borderpad=0.3, frameon=True, framealpha=0.9,
          edgecolor="none", fontsize=7)
ax.set_xlabel("Sun altitude (deg)"); ax.set_ylabel("Moon altitude (deg)"); minor(ax)
save_fig(fig, "fig01_regime_selection"); plt.close(fig)
un = REGIME_OF == "unassigned"; sa, ma = m.SUNALT.to_numpy(), m.MOONALT.to_numpy()
print(f"Fig. 1: {len(m):,} exposures; " + ", ".join(f"{k} {v:,}" for k, v in N_REG.items()) +
      f"; unassigned inside the Moon altitude quadrant {int((un & (sa < -20) & (ma > 5)).sum()):,}, inside the Twilight quadrant "
      f"{int((un & (sa > -20) & (ma <= -5)).sum()):,}, inside the Dark quadrant {int((un & (sa < -20) & (ma < -5)).sum()):,}")

# ---- Fig. 2: observed distributions by regime (2 x 2) ----------------------------------------
PANELS = [("g", 44, None), ("z", 44, None), ("OH", 44, None), ("OI doublet", 44, None)]
fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 0.72 * FIG_W))
print("Fig. 2 (per-regime normalised densities, common bin edges within a panel):")
for ax, (key, nb, _), lab in zip(axes.ravel(), PANELS, "abcd"):
    v = {k: F[REGIME_OF == k, FI[key]] for k in REGIMES}
    pooled = np.concatenate(list(v.values())); pooled = pooled[np.isfinite(pooled)]
    lo, hi = np.percentile(pooled, [0.25, 99.75])
    edges = np.linspace(lo, hi, nb + 1)
    for k in REGIMES:
        x = v[k][np.isfinite(v[k])]
        # density normalised to the regime's full count, so mass beyond the plotted range is not redistributed
        h, _ = np.histogram(x, bins=edges); dens = h / (len(x) * np.diff(edges))
        ax.stairs(dens, edges, color=REGIME_COLORS[k], lw=1.2, ls=REGIME_LS[k], zorder=3)      # outlines only: the regimes overlap heavily
        out = np.mean((x < lo) | (x > hi))
        print(f"   {key:10s} {k:9s} N={len(x):5d} median {np.median(x):9.3f}  16-84% [{np.percentile(x, 16):9.3f}, {np.percentile(x, 84):9.3f}]  "
              f"99th pct {np.percentile(x, 99):9.3f}  outside plotted range {100 * out:.2f}%  negative {100 * np.mean(x < 0) if not IS_MAG[key] else 0:.2f}%")
    if IS_MAG[key]:
        ax.invert_xaxis(); ax.set_xlabel(f"{FEAT_LABEL[key]} ({MAG_UNIT})")           # magnitudes decrease to the right (caption)
    else:
        ax.set_xlabel(f"{FEAT_LABEL[key]} ({INT_UNIT})")                                # linear density, as in the draft
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True); ax.yaxis.get_offset_text().set_fontsize(7)
    ax.set_ylim(0, None)
    ax.set_xlim(edges[0], edges[-1]) if not IS_MAG[key] else ax.set_xlim(edges[-1], edges[0])
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    panel_label(ax, f"({lab})", x=0.9, y=0.95, fontsize=8.5)
for ax in axes[:, 0]: ax.set_ylabel("Probability density")
handles = [Line2D([0], [0], color=REGIME_COLORS[k], lw=1.3, ls=REGIME_LS[k], label=f"{REGIME_LABEL[k]} ($N$ = {N_REG[k]:,})") for k in REGIMES]
fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0), handlelength=2.6, columnspacing=2.2)
fig.subplots_adjust(hspace=0.33, wspace=0.2, top=0.935, bottom=0.1, left=0.09, right=0.985)
save_fig(fig, "fig02_observed_distributions"); plt.close(fig)

# Fig. A1 is not built here: s0b_dr1_alignment.py shows that the June 2021 "blue excess" of the draft's
# Fig. 1 comes from FLUX rows that are permuted against METADATA within 2021 June in the DR1 VAC file.
print("DONE s0_data_figs")
