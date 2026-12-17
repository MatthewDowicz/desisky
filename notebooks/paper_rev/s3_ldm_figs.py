# Step 2 (LDM figures), all from the caches written by s3_ldm_draws.py:
#   Fig. 6  : one Dark conditional ensemble (full range + three zooms)
#   Fig. 7, A2, A3 : measured vs generated marginals (one draw per LDM validation exposure); 1-D EMD = W_1, printed in mag
#                    for the bands and as W_1 / IQR of the measured values for the airglow features
#   Fig. 8  : binned conditional trends (all 100 draws of the 100-draw ensembles)
#   tables/ldm_emd.csv, ldm_trends.csv, ldm_rank.csv, ldm_summary.txt
from rev_common import *
from scipy.stats import wasserstein_distance, kstest
from matplotlib.legend_handler import HandlerTuple
from desisky.data._spectral import LINE_BANDS
out = []
def say(s=""):
    print(s, flush=True); out.append(s)

POP = {k: np.load(f"{CACHE}/pop_{k}.npz") for k in REGIMES}
ENS = {k: np.load(f"{CACHE}/ens_{k}.npz") for k in REGIMES}
row_of = pd.Series(np.arange(len(meta_train)), index=meta_train.EXPID.to_numpy())
META = {k: meta_train.iloc[row_of[POP[k]["expid"]].to_numpy()].reset_index(drop=True) for k in REGIMES}
for k in REGIMES: assert (POP[k]["expid"] == ENS[k]["expid"]).all() and np.array_equal(POP[k]["obs"], ENS[k]["obs"], equal_nan=True)
N_VAL = {k: len(POP[k]["expid"]) for k in REGIMES}
LDM_NAME = {k: f"{REGIME_LABEL[k]} LDM" for k in REGIMES}

# ============ Fig. 6: Dark conditional ensemble for one validation exposure ============
ex = np.load(f"{CACHE}/fig6_example.npz"); real, gen = ex["real"], ex["flux_one"]; K = len(gen)
med, p16, p84 = np.median(gen, axis=0), np.percentile(gen, 16, axis=0), np.percentile(gen, 84, axis=0)
f_real, f_gen = features(real[None])[0], features(gen)
say(f"== Fig. 6: Dark validation row {int(ex['val_row'])}, EXPID {int(ex['expid'])}, NIGHT {int(ex['night'])}; {K} draws at fixed metadata ==")
say("   conditioning: " + ", ".join(f"{c} {v:.2f}" for c, v in zip(ex["cond_cols"], ex["cond"])))
bb_pct = {b: 100 * (10 ** (-0.4 * (np.median(f_gen[:, FI[b]]) - f_real[FI[b]])) - 1) for b in BANDS}
ln = {k: (f_real[FI[k]], np.median(f_gen[:, FI[k]]), *np.percentile(f_gen[:, FI[k]], [16, 84])) for k in LINE_KEYS}
say("   broadband flux, 100 x (generated median / measured - 1): " + ", ".join(f"{b} {v:+.1f}%" for b, v in bb_pct.items()) +
    "   [draft Fig. 11: V -6.4, g -4.2, r -5.7, z -6.5]")
say("   measured magnitude inside the 16-84% range of the draws: " +
    ", ".join(f"{b} {bool(np.percentile(f_gen[:, FI[b]], 16) <= f_real[FI[b]] <= np.percentile(f_gen[:, FI[b]], 84))}" for b in BANDS))
say("   integrated intensities (each draw measured, then summarised): measured | draws median [16%, 84%] | 100 x (median / measured - 1)")
for k, (o, m_, a, b) in ln.items():
    say(f"      {k:11s} {o:8.2f} | {m_:8.2f} [{a:8.2f}, {b:8.2f}] | {100 * (m_ / o - 1):+6.1f}%   measured inside 16-84%: {bool(a <= o <= b)}")
say("      [draft Fig. 12: OI 5577 -5.3, NI 5200 -18.7, Na I D -19.3, OI doublet -7.7, OH +0.8, O2(0-1) -13.5]")

ZOOMS = [(4750, 5000, "4750–5000 Å"), (5885, 5903, "Na I D"), (8600, 8750, r"O$_2$(0–1) region")]
c = REGIME_COLORS["dark"]; BAND6 = dict(color=c, alpha=0.30, lw=0)
fig = plt.figure(figsize=(FIG_W, 0.76 * FIG_W))
gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 1.0], hspace=0.36, wspace=0.27)
# (a) measured spectrum over the pointwise 16-84% band of the 100 realizations; the median is drawn in the zooms only
ax = fig.add_subplot(gs[0, :])
ax.fill_between(wl, np.clip(p16, 1e-3, None), p84, zorder=1, **BAND6)
ax.plot(wl, real, color=C_MEAS, lw=0.4, zorder=3)
for lo, hi, _ in ZOOMS: ax.axvspan(lo, hi, color="0.5", alpha=0.15, lw=0, zorder=0)
ax.set_yscale("log"); ax.set_ylim(0.2, 300); ax.set_xlim(3550, 9900)
ax.set_xlabel("Wavelength (Å)"); ax.set_ylabel(FLUX_LABEL, fontsize=7); ax.xaxis.set_minor_locator(AutoMinorLocator())
panel_label(ax, "(a)", x=0.012)
ax.legend(handles=[Line2D([], [], color=C_MEAS, lw=1.0, label="Measured DESI sky"),
                   Line2D([], [], color=c, lw=1.3, label="LDM median (b–d)"),
                   Patch(facecolor=c, alpha=0.30, lw=0, label="LDM 16th–84th percentiles")],
          loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7.2, handlelength=2.4, ncol=3, columnspacing=2.0)
for n, (lo, hi, name) in enumerate(ZOOMS):
    ax = fig.add_subplot(gs[1, n]); w = (wl >= lo - 1) & (wl <= hi + 1); win = (wl >= lo) & (wl <= hi)
    ax.fill_between(wl[w], p16[w], p84[w], zorder=1, **BAND6)
    ax.plot(wl[w], med[w], color=c, lw=1.3, zorder=2)
    ax.plot(wl[w], real[w], color=C_MEAS, lw=0.8, zorder=3)              # measured last, so coincident peaks stay visible
    # limits from the window itself: the higher of the measured peak and the upper percentile boundary, plus 7% headroom
    y_hi, y_lo = max(real[win].max(), p84[win].max()), min(real[win].min(), p16[win].min())
    ax.set_xlim(lo, hi); ax.set_ylim(y_lo - 0.04 * (y_hi - y_lo), y_hi + 0.07 * (y_hi - y_lo)); ax.set_xlabel("Wavelength (Å)"); minor(ax)
    ax.set_title(f"({'bcd'[n]}) {name}", pad=3, fontsize=8)
    if n == 0:
        ax.set_ylabel("Surface brightness\n(same units)", fontsize=7)
        r = 100 * (gen[:, win].mean(axis=1) / real[win].mean() - 1)
        say(f"   4750-5000 A mean surface brightness: measured {real[win].mean():.3f}; per-draw 100 x (generated / measured - 1): "
            f"median {np.median(r):+.1f}%, 16-84% [{np.percentile(r, 16):+.1f}, {np.percentile(r, 84):+.1f}]")
    say(f"   panel ({'bcd'[n]}) {lo}-{hi} A: measured peak {real[win].max():.2f}, median peak {med[win].max():.2f}, 84th-percentile peak {p84[win].max():.2f}; "
        f"measured inside the pointwise 16-84% band at {100 * np.mean((real[win] >= p16[win]) & (real[win] <= p84[win])):.0f}% of pixels")
all_px = (real >= p16) & (real <= p84)
say(f"   all {len(wl)} pixels: measured inside the pointwise 16-84% band at {100 * all_px.mean():.0f}%, above it at {100 * np.mean(real > p84):.0f}%, below at {100 * np.mean(real < p16):.0f}%")
save_fig(fig, "fig06_dark_conditional_ensemble"); plt.close(fig)

# ============ marginals: Fig. 7, A2, A3 and the EMD table ============
def finite(v): return v[np.isfinite(v)]
rows = []; EMD_K = {}
for kind in REGIMES:
    obs, genp, draws = POP[kind]["obs"], POP[kind]["gen"], ENS[kind]["draws"]
    for j, key in enumerate(FEAT_KEYS):
        o, g = finite(obs[:, j]), finite(genp[:, j])
        emd_k = np.array([wasserstein_distance(o, finite(draws[:, i, j])) for i in range(draws.shape[1])])
        hw = 0.5 * (np.percentile(o, 84) - np.percentile(o, 16))
        iqr = np.percentile(o, 75) - np.percentile(o, 25)            # measured validation values, unbinned, no range cut
        EMD_K[kind, key] = emd_k / iqr
        rows.append(dict(regime=kind, observable=key, n_obs=len(o), n_gen=len(g), emd=wasserstein_distance(o, g),
                         obs_iqr=iqr, emd_over_obs_iqr=wasserstein_distance(o, g) / iqr, emd_over_obs_iqr_100draws_median=np.median(emd_k) / iqr,
                         emd_over_obs_iqr_100draws_p16=np.percentile(emd_k, 16) / iqr, emd_over_obs_iqr_100draws_p84=np.percentile(emd_k, 84) / iqr,
                         emd_100draws_median=np.median(emd_k), emd_100draws_p16=np.percentile(emd_k, 16), emd_100draws_p84=np.percentile(emd_k, 84),
                         obs_median=np.median(o), gen_median=np.median(g), median_shift=np.median(g) - np.median(o),
                         obs_halfwidth=hw, emd_over_obs_halfwidth=wasserstein_distance(o, g) / hw,
                         width_ratio=(np.percentile(g, 84) - np.percentile(g, 16)) / (2 * hw),
                         obs_mean=o.mean(), gen_mean=g.mean()))
emd = pd.DataFrame(rows); emd.to_csv(f"{TABLES}/ldm_emd.csv", index=False)
EMD = {(r.regime, r.observable): r.emd for r in emd.itertuples()}
EMD_IQR = {(r.regime, r.observable): r.emd_over_obs_iqr for r in emd.itertuples()}
say("\n== marginals: one draw per LDM validation exposure (seed 42); EMD in mag (bands) or 1e-17 erg/s/cm2/arcsec2 (lines) ==")
say(f"   N (valid observed / generated): " + "; ".join(f"{k} {N_VAL[k]}" for k in REGIMES) + "; non-finite generated values: " +
    str({(r.regime, r.observable): N_VAL[r.regime] - r.n_gen for r in emd.itertuples() if r.n_gen != N_VAL[r.regime]} or "none"))
with pd.option_context("display.width", 250, "display.float_format", "{:.4g}".format):
    say("   " + emd[["regime", "observable", "emd", "emd_100draws_median", "emd_100draws_p16", "emd_100draws_p84", "median_shift",
                     "obs_iqr", "emd_over_obs_iqr", "emd_over_obs_iqr_100draws_p16", "emd_over_obs_iqr_100draws_p84", "width_ratio"]].to_string(index=False).replace("\n", "\n   "))
# stability of the airglow ordering by W_1 / IQR: repeat the one-draw-per-exposure score for each of the 100 draw indices of the ensembles
say("   airglow features ordered by W_1 / IQR (largest first), repeated over the 100 draw indices of the seed-2026 ensembles:")
for kind in REGIMES:
    S = np.column_stack([EMD_K[kind, k] for k in LINE_KEYS]); pos = (-S).argsort(axis=1).argsort(axis=1) + 1      # position 1 = largest score
    orders, counts = np.unique((-S).argsort(axis=1), axis=0, return_counts=True); top = orders[np.argmax(counts)]
    say(f"      {REGIME_LABEL[kind]:8s}: most frequent ordering " + " > ".join(LINE_KEYS[i] for i in top) + f" in {counts.max()} of {len(S)} draw indices "
        f"({len(orders)} distinct orderings); positions spanned: " + ", ".join(f"{k} {pos[:, i].min()}-{pos[:, i].max()}" for i, k in enumerate(LINE_KEYS)))
    say("                score, median [16%, 84%] over draw indices: " + ", ".join(f"{k} {np.median(S[:, i]):.2f} [{np.percentile(S[:, i], 16):.2f}, {np.percentile(S[:, i], 84):.2f}]" for i, k in enumerate(LINE_KEYS))
        + "; seed-42 draw shown in the figures: " + ", ".join(f"{k} {EMD_IQR[kind, k]:.2f}" for k in LINE_KEYS))
say("   broadband W_1 (mag) and W_1 / IQR of the measured values, seed-42 draw shown in the figures [median, 16%, 84% of the score over the 100 draw indices]:")
for kind in REGIMES:
    say(f"      {REGIME_LABEL[kind]:8s}: " + "; ".join(f"{k} {EMD[kind, k]:.3f} mag, IQR {EMD[kind, k] / EMD_IQR[kind, k]:.3f} mag, score {EMD_IQR[kind, k]:.2f} "
        f"[{np.median(EMD_K[kind, k]):.2f}, {np.percentile(EMD_K[kind, k], 16):.2f}, {np.percentile(EMD_K[kind, k], 84):.2f}]" for k in BANDS))
# sensitivity of the scores to which exposures and realizations enter: resample validation exposures with replacement within a regime
# (each keeps its measured values and its own metadata), take one random realization of the 100 for each resampled exposure, and
# recompute W_1 and the measured IQR on the resample
NBOOT = 2000; rng = np.random.default_rng(20261124); BOOT = {}
for kind in REGIMES:
    obs, draws = ENS[kind]["obs"], ENS[kind]["draws"]; n = len(obs)
    W = np.empty((NBOOT, len(FEAT_KEYS))); Q = np.empty_like(W)
    for t in range(NBOOT):
        i = rng.integers(0, n, n); o_, g_ = obs[i], draws[i, rng.integers(0, draws.shape[1], n)]
        for j in range(len(FEAT_KEYS)):
            oo = finite(o_[:, j]); W[t, j] = wasserstein_distance(oo, finite(g_[:, j])); Q[t, j] = np.percentile(oo, 75) - np.percentile(oo, 25)
    for j, key in enumerate(FEAT_KEYS): BOOT[kind, key] = (W[:, j], W[:, j] / Q[:, j])
pct = lambda v: np.percentile(v, [50, 16, 84, 2.5, 97.5])
pd.DataFrame([dict(regime=kind, observable=key, n_boot=NBOOT, emd_seed42=EMD[kind, key], emd_over_obs_iqr_seed42=EMD_IQR[kind, key],
                   **{f"emd_{q}": v for q, v in zip(("median", "p16", "p84", "p2.5", "p97.5"), pct(BOOT[kind, key][0]))},
                   **{f"emd_over_obs_iqr_{q}": v for q, v in zip(("median", "p16", "p84", "p2.5", "p97.5"), pct(BOOT[kind, key][1]))})
              for kind in REGIMES for key in FEAT_KEYS]).to_csv(f"{TABLES}/ldm_emd_bootstrap.csv", index=False)
say(f"   exposure bootstrap ({NBOOT} resamples per regime; exposures resampled with replacement, one random realization each, W_1 and IQR recomputed):")
for key in FEAT_KEYS:
    say(f"      {key:11s} " + "; ".join("{} W_1 {:.3g} [{:.3g}, {:.3g}], score {:.2f} [{:.2f}, {:.2f}] (95% {:.2f}-{:.2f})".format(
        REGIME_LABEL[kind], *pct(BOOT[kind, key][0])[:3], *pct(BOOT[kind, key][1])) for kind in REGIMES))
say("      fraction of resamples (regimes resampled independently) in which the Twilight score is below the Dark score / raw Twilight W_1 below raw Dark W_1: " +
    "; ".join(f"{k} {np.mean(BOOT['twilight', k][1] < BOOT['dark', k][1]):.3f} / {np.mean(BOOT['twilight', k][0] < BOOT['dark', k][0]):.3f}" for k in BANDS))
say("      fraction in which Twilight has the largest score of the three regimes: " +
    "; ".join(f"{k} {np.mean((BOOT['twilight', k][1] > BOOT['dark', k][1]) & (BOOT['twilight', k][1] > BOOT['moon', k][1])):.3f}" for k in FEAT_KEYS))
say("      fraction in which the Moon score is below the Dark score: " + "; ".join(f"{k} {np.mean(BOOT['moon', k][1] < BOOT['dark', k][1]):.3f}" for k in BANDS))
d = emd[emd.regime == "dark"].set_index("observable").emd
say("   cross-check, Dark EMD: " + ", ".join(f"{k} {d[k]:.3f}" for k in BANDS) + "  [draft 0.017, 0.025, 0.027, 0.033]; " +
    ", ".join(f"{k} {d[k]:.3g}" for k in LINE_KEYS) + "  [draft 4.14, 1.95, 3.66, 28, 9.8, 0.0873]")

NBINS = {"dark": 36, "moon": 28, "twilight": 12}
PCT = {"dark": (0.5, 99.5), "moon": (0.5, 99.5), "twilight": (2.5, 97.5)}
def emd_text(kind, key):
    """W_1 divided by the IQR of the measured validation values of that observable and regime (every panel; raw W_1 stays in the table)."""
    return f"$W_1/\\mathrm{{IQR}}_{{\\rm DESI}}$ = {EMD_IQR[kind, key]:.2f}"
def marginal_figure(keys, name, row_h):
    fig, axes = plt.subplots(len(keys), 3, figsize=(FIG_W, row_h * len(keys) + 0.39), squeeze=False)
    for a, key in enumerate(keys):
        for b, kind in enumerate(REGIMES):
            ax = axes[a, b]; j = FI[key]; o, g = finite(POP[kind]["obs"][:, j]), finite(POP[kind]["gen"][:, j])
            lo, hi = np.percentile(np.r_[o, g], PCT[kind]); edges = np.linspace(lo, hi, NBINS[kind] + 1)
            # densities normalised to the full counts, so values beyond the plotted range are not redistributed
            ho = np.histogram(o, bins=edges)[0] / (len(o) * np.diff(edges)); hg = np.histogram(g, bins=edges)[0] / (len(g) * np.diff(edges))
            ax.stairs(ho, edges, fill=True, color=C_MEAS_FILL, lw=0, zorder=1); ax.stairs(ho, edges, color=C_MEAS, lw=0.7, zorder=2)
            ax.stairs(hg, edges, color=REGIME_COLORS[kind], lw=1.15, zorder=3)
            ax.set_xlim((hi, lo) if IS_MAG[key] else (lo, hi)); ax.set_ylim(0, 1.42 * max(ho.max(), hg.max()))
            ax.locator_params(axis="x", nbins=5); ax.locator_params(axis="y", nbins=3); minor(ax)
            ax.text(0.04, 0.95, emd_text(kind, key), transform=ax.transAxes, ha="left", va="top", fontsize=6.6, color="0.1")
            n_out = int(((o < lo) | (o > hi)).sum()), int(((g < lo) | (g > hi)).sum())
            if name.startswith("figA"): print(f"   {name[:5]} {key:10s} {kind:9s} range [{lo:.4g}, {hi:.4g}], {NBINS[kind]} bins; outside range: measured {n_out[0]}, generated {n_out[1]}")
            if a == 0: ax.set_title(f"{REGIME_LABEL[kind]} ($N$ = {len(o)})", pad=4)
            if b == 0: ax.set_ylabel("Probability density", fontsize=7)
            if b == 1: ax.set_xlabel(f"{FEAT_LABEL[key]} ({MAG_UNIT if IS_MAG[key] else INT_UNIT})", fontsize=7.5)
    handles = [Patch(facecolor=C_MEAS_FILL, edgecolor=C_MEAS, lw=0.7, label="measured DESI")] + \
              [Line2D([], [], color=REGIME_COLORS[k], lw=1.3, label=LDM_NAME[k]) for k in REGIMES]
    top = 1 - 0.24 / fig.get_figheight()
    fig.subplots_adjust(hspace=0.46 if len(keys) > 2 else 0.42, wspace=0.30, top=top - 0.22 / fig.get_figheight(), bottom=0.42 / fig.get_figheight(), left=0.085, right=0.985)
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.535, 1.0), columnspacing=1.6, handlelength=2.0)
    save_fig(fig, name); plt.close(fig)
marginal_figure(["g", "OI 5577"], "fig07_ldm_marginals", 1.42)
marginal_figure(BANDS, "figA2_ldm_broadband_marginals", 1.36)
marginal_figure(LINE_KEYS, "figA3_ldm_airglow_marginals", 1.30)

# ============ Fig. 8: binned conditional trends ============
ROWS8 = ["g", "z", "OI 5577", "OI doublet"]            # the other six observables stay in tables/ldm_trends.csv
COORD = {"dark": ("OBSALT", "Observing altitude (deg)"), "moon": ("MOONSEP", "Moon–target separation (deg)"), "twilight": ("SUNALT", "Sun altitude (deg)")}
NB8 = {"dark": 10, "moon": 8, "twilight": 5}; K8 = 100; C_BOUND = "0.45"
def binned(idx, v, nb):
    """Equal-weight statistics of v (n_exposures x n_per_exposure) in the bins idx of the exposures."""
    S = {"n": [], "mean": [], "p16": [], "p84": [], "median": []}
    for b in range(nb):
        x = finite(v[idx == b].ravel())
        S["n"].append(len(x)); S["mean"].append(x.mean()); S["median"].append(np.median(x))
        S["p16"].append(np.percentile(x, 16)); S["p84"].append(np.percentile(x, 84))
    return {k: np.asarray(v_) for k, v_ in S.items()}
H8 = 1.24 * len(ROWS8) + 0.92
fig, axes = plt.subplots(len(ROWS8), 3, figsize=(FIG_W, H8), sharex="col")
trend_rows = []
say(f"\n== Fig. 8: binned trends; all {K8} draws per exposure of the seed-2026 ensembles (50 Heun steps), equal-population bins of the measured coordinate ==")
for b, kind in enumerate(REGIMES):
    col, xlabel = COORD[kind]; x = META[kind][col].to_numpy(float); nb = NB8[kind]
    edges = np.quantile(x, np.linspace(0, 1, nb + 1)); idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, nb - 1)
    xc = np.array([x[idx == i].mean() for i in range(nb)]); counts = np.bincount(idx, minlength=nb)
    say(f"   {REGIME_LABEL[kind]}: {col} {x.min():.1f} to {x.max():.1f}; {nb} bins, exposures per bin {counts.tolist()} (x {K8} draws); "
        f"edges {np.round(edges, 1).tolist()}")
    for a, key in enumerate(ROWS8 + [k for k in FEAT_KEYS if k not in ROWS8]):
        j = FI[key]; So = binned(idx, ENS[kind]["obs"][:, j:j + 1], nb); Sg = binned(idx, ENS[kind]["draws"][:, :K8, j], nb)
        dmean = Sg["mean"] - So["mean"]; hwo, hwg = 0.5 * (So["p84"] - So["p16"]), 0.5 * (Sg["p84"] - Sg["p16"])
        trend_rows.append(dict(regime=kind, observable=key, coordinate=col, n_bins=nb, n_per_bin=str(counts.tolist()),
                               n_nonfinite_draws=int((~np.isfinite(ENS[kind]["draws"][:, :K8, j])).sum()),
                               mean_abs_diff=np.mean(np.abs(dmean)), signed_offset=np.mean(dmean), max_abs_diff=np.max(np.abs(dmean)),
                               mean_abs_diff_over_obs_halfwidth=np.mean(np.abs(dmean) / hwo), width_ratio=np.median(hwg / hwo),
                               mean_abs_diff_of_medians=np.mean(np.abs(Sg["median"] - So["median"])),
                               slope_obs=np.polyfit(xc, So["mean"], 1)[0], slope_gen=np.polyfit(xc, Sg["mean"], 1)[0],
                               obs_first_bin=So["mean"][0], obs_last_bin=So["mean"][-1], gen_first_bin=Sg["mean"][0], gen_last_bin=Sg["mean"][-1]))
        if key not in ROWS8: continue
        ax = axes[a, b]; c = REGIME_COLORS[kind]
        ax.fill_between(xc, Sg["p16"], Sg["p84"], color=c, alpha=0.22, lw=0, zorder=1)          # LDM spread: the only filled band
        for q in ("p16", "p84"): ax.plot(xc, So[q], color=C_BOUND, lw=0.6, zorder=2)              # measured spread: two boundary lines
        ax.plot(xc, So["mean"], color=C_MEAS, lw=0.9, marker="o", ms=2.6, zorder=4)
        ax.plot(xc, Sg["mean"], color=c, lw=0.9, ls=DASH, marker="s", ms=2.6, zorder=5)
        if IS_MAG[key]: ax.invert_yaxis()
        y0, y1 = ax.get_ylim(); ax.set_ylim(y0, y1 + 0.20 * (y1 - y0))
        ax.locator_params(axis="y", nbins=4); minor(ax)
        panel_label(ax, FEAT_LABEL[key], x=0.04, y=0.95, fontsize=7)
        if a == 0: ax.set_title(f"{REGIME_LABEL[kind]} ($N$ = {N_VAL[kind]}, {nb} bins)", pad=4)
        if a == len(ROWS8) - 1: ax.set_xlabel(xlabel)
handles = [Line2D([], [], color=C_MEAS, lw=0.9, marker="o", ms=3, label="DESI mean"),
           Line2D([], [], color=C_BOUND, lw=0.6, label="DESI 16th–84th percentiles"),
           (Line2D([], [], color=REGIME_COLORS["dark"], lw=0.9, ls=DASH, marker="s", ms=3), Line2D([], [], color=REGIME_COLORS["moon"], lw=0.9, ls=DASH, marker="s", ms=3),
            Line2D([], [], color=REGIME_COLORS["twilight"], lw=0.9, ls=DASH, marker="s", ms=3)),
           tuple(Patch(facecolor=REGIME_COLORS[k], alpha=0.22, lw=0) for k in REGIMES)]
labels8 = [h.get_label() for h in handles[:2]] + ["LDM mean", "LDM 16th–84th percentiles"]
fig.subplots_adjust(hspace=0.09, wspace=0.27, top=1 - 0.50 / H8, bottom=0.42 / H8, left=0.115, right=0.985)
fig.legend(handles, labels8, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.0), columnspacing=1.4, handlelength=2.6, fontsize=7,
           handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)})
pos_m, pos_l = axes[1, 0].get_position(), axes[-1, 0].get_position()
fig.text(0.012, 0.5 * (axes[0, 0].get_position().y1 + pos_m.y0), f"Sky brightness ({MAG_UNIT})", rotation=90, ha="left", va="center", fontsize=7.4)
fig.text(0.012, 0.5 * (axes[2, 0].get_position().y1 + pos_l.y0), f"Integrated intensity ({INT_UNIT})", rotation=90, ha="left", va="center", fontsize=7.4)
save_fig(fig, "fig08_ldm_conditional_trends"); plt.close(fig)
trends = pd.DataFrame(trend_rows); trends.to_csv(f"{TABLES}/ldm_trends.csv", index=False)
assert kind == "twilight"                         # idx still holds the Twilight bins of the loop above
say("   Twilight, LDM bin mean / measured bin mean in the five Sun-altitude bins (faintest twilight first):")
for key in LINE_KEYS:
    j = FI[key]; So = binned(idx, ENS["twilight"]["obs"][:, j:j + 1], NB8["twilight"]); Sg = binned(idx, ENS["twilight"]["draws"][:, :K8, j], NB8["twilight"])
    say(f"      {key:11s} " + "  ".join(f"{g_:7.1f}/{o_:7.1f} ({g_ / o_:5.2f})" for g_, o_ in zip(Sg["mean"], So["mean"])))
with pd.option_context("display.width", 250, "display.float_format", "{:.4g}".format):
    say("   bin-mean differences, generated - measured (all ten observables; the figure shows six):")
    say("   " + trends[["regime", "observable", "mean_abs_diff", "signed_offset", "max_abs_diff", "mean_abs_diff_over_obs_halfwidth", "width_ratio",
                        "mean_abs_diff_of_medians", "slope_obs", "slope_gen", "n_nonfinite_draws"]].to_string(index=False).replace("\n", "\n   "))
t = trends[trends.regime == "dark"].set_index("observable").mean_abs_diff
say("   cross-check, Dark mean |bin-mean difference|: " + ", ".join(f"{k} {t[k]:.3f}" for k in BANDS) + "  [old Fig. 16, 250 steps: 0.017, 0.028, 0.017, 0.036]")

# ============ empirical ranks (K = 100 draws at each exposure's metadata, seed 2026) ============
rank_rows = []
for kind in REGIMES:
    obs, draws = ENS[kind]["obs"], ENS[kind]["draws"]; Kd = draws.shape[1]
    for j, key in enumerate(FEAT_KEYS):
        ok = np.isfinite(obs[:, j]); o, dr = obs[ok, j], draws[ok, :, j]
        pit = np.nansum(dr < o[:, None], axis=1) / np.isfinite(dr).sum(axis=1)     # fraction of the finite draws below the measurement
        cc = np.isfinite(dr).all(axis=1)                                          # exposures with all draws finite (draft convention)
        lo68, hi68 = np.nanpercentile(dr, [16, 84], axis=1); lo95, hi95 = np.nanpercentile(dr, [2.5, 97.5], axis=1)
        rank_rows.append(dict(regime=kind, observable=key, n=int(ok.sum()), K=Kd, n_nonfinite_draws=int((~np.isfinite(dr)).sum()),
                              rank_mean=pit.mean(), n_complete_case=int(cc.sum()), rank_mean_complete_case=pit[cc].mean(), rank_median=np.median(pit), rank_mean_se=pit.std(ddof=1) / np.sqrt(len(pit)),
                              cov68=np.mean((o >= lo68) & (o <= hi68)), cov95=np.mean((o >= lo95) & (o <= hi95)),
                              frac_rank_below_0p05=np.mean(pit < 0.05), frac_rank_above_0p95=np.mean(pit > 0.95), ks_p_uniform=kstest(pit, "uniform").pvalue))
rank = pd.DataFrame(rank_rows); rank.to_csv(f"{TABLES}/ldm_rank.csv", index=False)
say(f"\n== empirical rank = fraction of the {Kd} fixed-metadata draws below the measured value (uniform, mean 0.5, if calibrated) ==")
say(f"   expected coverage of the 16-84% / 2.5-97.5% draw ranges for K = {Kd}: {expected_coverage(Kd, 0.68):.3f} / {expected_coverage(Kd, 0.95):.3f}")
say("   bands: rank < 0.5 = measured sky brighter than most draws; lines: rank > 0.5 = measured line stronger than most draws")
with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
    say("   " + rank[["regime", "observable", "n", "rank_mean", "rank_mean_se", "rank_median", "cov68", "cov95", "frac_rank_below_0p05",
                      "frac_rank_above_0p95", "n_nonfinite_draws", "n_complete_case", "rank_mean_complete_case"]].to_string(index=False).replace("\n", "\n   "))
tw = rank[rank.regime == "twilight"].set_index("observable").rank_mean
say("   cross-check, Twilight mean rank: " + ", ".join(f"{k} {tw[k]:.3f}" for k in FEAT_KEYS))
say("   [draft: V 0.405, g 0.387, r 0.417, z 0.425, OI 5577 0.833, Na I D 0.740, OI doublet 0.425, OH 0.568, O2(0-1) 0.812, NI 5200 0.438]")
open(f"{TABLES}/ldm_summary.txt", "w").write("\n".join(out) + "\n")
print("DONE s3_ldm_figs")
