# Figure 16 with the Loa checkpoints: conditional validation vs observation altitude (dark).
import sys; sys.path.insert(0, '/tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad')
from loa_common import *
SEED, K_DRAWS, NUM_STEPS, N_BINS, COND = 2026, 4, 250, 10, "OBSALT"
meta_dv, flux_dv, cond_dv, n_train = regime_split("dark")
N = len(meta_dv)
sampler = loa_sampler("dark", NUM_STEPS)
flux_gen = sample_batched(sampler, np.repeat(cond_dv, K_DRAWS, axis=0), SEED, batch=1024)
print(f"{N} validation exposures x {K_DRAWS} draws = {len(flux_gen)} generated spectra")
feat_real, feat_gen = features(wl, flux_dv), features(wl, flux_gen)
cond_real = meta_dv[COND].to_numpy(dtype=float); cond_gen = np.repeat(cond_real, K_DRAWS)
np.savez(f"{SCRATCH}/fig16_loa.npz", feat_real=feat_real, feat_gen=feat_gen, cond_real=cond_real, cond_gen=cond_gen)

def binned_stats(cond, feats, edges):
    idx = np.clip(np.digitize(cond, edges) - 1, 0, len(edges) - 2)
    out = {"x": [], "mean": [], "q16": [], "q84": []}
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() < 3: continue
        out["x"].append(cond[m].mean()); out["mean"].append(np.nanmean(feats[m], axis=0))
        out["q16"].append(np.nanpercentile(feats[m], 16, axis=0)); out["q84"].append(np.nanpercentile(feats[m], 84, axis=0))
    return {k: np.asarray(v) for k, v in out.items()}
edges = np.quantile(cond_real, np.linspace(0, 1, N_BINS + 1))
S_real, S_gen = binned_stats(cond_real, feat_real, edges), binned_stats(cond_gen, feat_gen, edges)

fig, axes = plt.subplots(5, 2, figsize=(FIG_W, 1.15 * FIG_W), sharex=True)
for j, (ax, lab) in enumerate(zip(axes.ravel(), FEAT_LABELS)):
    ax.fill_between(S_real["x"], S_real["q16"][:, j], S_real["q84"][:, j], color=C_REAL, alpha=0.15, lw=0)
    ax.fill_between(S_gen["x"], S_gen["q16"][:, j], S_gen["q84"][:, j], color=C_GEN, alpha=0.2, lw=0)
    ax.plot(S_real["x"], S_real["mean"][:, j], "-", color=C_REAL, lw=1.0, marker="o", ms=2.5)
    ax.plot(S_gen["x"], S_gen["mean"][:, j], ls=DASH, color=C_GEN, lw=1.0, marker="s", ms=2.5)
    ax.text(0.03, 0.9, lab, transform=ax.transAxes, ha="left", va="top", fontsize=8)
    ax.xaxis.set_minor_locator(AutoMinorLocator()); ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.locator_params(axis="y", nbins=4)
for ax in axes[-1, :]: ax.set_xlabel("Observation altitude (deg)")
for ax in axes[:2, 0]: ax.set_ylabel(r"Sky brightness (mag arcsec$^{-2}$)", fontsize=7.5)
for ax in axes[2:, 0]: ax.set_ylabel(r"Line flux ($10^{-17}$ erg s$^{-1}$ cm$^{-2}$)", fontsize=7.5)
handles = [Line2D([], [], color=C_REAL, lw=1.0, marker="o", ms=3, label="DESI (validation)"),
           Patch(facecolor=C_REAL, alpha=0.15, label="DESI 16–84%"),
           Line2D([], [], color=C_GEN, lw=1.0, ls=DASH, marker="s", ms=3, label="desisky LDM"),
           Patch(facecolor=C_GEN, alpha=0.2, label="LDM 16–84%")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.982), columnspacing=1.4, handlelength=2.0)
fig.subplots_adjust(hspace=0.15, wspace=0.3, top=0.975)
save_fig(fig, f"fig_ldm_dark_conditional_obsalt{SFX}"); plt.close(fig)

FEAT_SHORT = ["V", "g", "r", "z", "[O I] 5577", "Na I D", "[O I] 6300+6364", "OH", "O2(0-1)", "[N I] 5200"]
UNITS = ["mag"] * 4 + ["1e-17 erg/s/cm2"] * 6
rows = []
for j, (name, unit) in enumerate(zip(FEAT_SHORT, UNITS)):
    d = S_gen["mean"][:, j] - S_real["mean"][:, j]
    real_hw = 0.5 * (S_real["q84"][:, j] - S_real["q16"][:, j]); gen_hw = 0.5 * (S_gen["q84"][:, j] - S_gen["q16"][:, j])
    rows.append(dict(feature=name, unit=unit, mean_abs_diff=np.mean(np.abs(d)),
                     mean_abs_diff_rel=np.mean(np.abs(d)) / np.mean(np.abs(S_real["mean"][:, j])) if unit != "mag" else np.nan,
                     mean_abs_diff_over_hw=np.mean(np.abs(d) / real_hw), signed_offset=np.mean(d),
                     width_ratio=np.median(gen_hw / real_hw),
                     slope_real=np.polyfit(S_real["x"], S_real["mean"][:, j], 1)[0],
                     slope_gen=np.polyfit(S_gen["x"], S_gen["mean"][:, j], 1)[0],
                     slope_ratio=np.polyfit(S_gen["x"], S_gen["mean"][:, j], 1)[0] / np.polyfit(S_real["x"], S_real["mean"][:, j], 1)[0]))
table_cv = pd.DataFrame(rows)
with pd.option_context("display.float_format", "{:.3f}".format): print(table_cv.to_string(index=False))
table_cv.to_csv(f"{SCRATCH}/fig16_stats_loa.csv", index=False)
print(f"Caption: {N} held-out dark exposures x {K_DRAWS} draws = {N*K_DRAWS}; {N_BINS} quantile bins of {N//N_BINS} real / {K_DRAWS*(N//N_BINS)} generated")
print("DONE fig16")
