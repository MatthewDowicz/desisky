# Step 2 (VAE): paired feature recovery on the shared InfoVAE validation set. Each validation
# spectrum is encoded, its posterior mean decoded, and the ten observables measured with the same
# routines on input and reconstruction. Outputs: cache/vae_pairs.csv (measurement table),
# tables/vae_recovery.{csv,tex} (bias / RMSE, all ten observables x three regimes),
# figs/fig04_vae_reconstruction (old Fig. 8) and figs/fig05_vae_feature_recovery (new).
from rev_common import *
from matplotlib.ticker import MaxNLocator

PAIRS = f"{CACHE}/vae_pairs.csv"
_, val_rows = vae_split()
meta_v = meta_train.iloc[val_rows].reset_index(drop=True); regime_v = REGIME_OF[val_rows]
X = np.asarray(flux_train[val_rows], dtype=np.float32)
vae, _ = load_model("vae", path=VAE_LOA); vae = eqx.nn.inference_mode(vae)
R = np.concatenate([np.asarray(vae.decode(vae.encode(jnp.asarray(X[s:s + 512]))[0])) for s in range(0, len(X), 512)])
mse = ((X - R) ** 2).mean(axis=1)
if not os.path.exists(PAIRS):
    F_in, F_rec = features(X), features(R)
    tab = pd.DataFrame({"EXPID": meta_v.EXPID, "NIGHT": meta_v.NIGHT, "split": "vae_val", "regime": regime_v, "mse": mse})
    for j, k in enumerate(FEAT_KEYS): tab[f"{k}|input"], tab[f"{k}|recon"] = F_in[:, j], F_rec[:, j]
    tab.to_csv(PAIRS, index=False)
tab = pd.read_csv(PAIRS); assert (tab.EXPID.to_numpy() == meta_v.EXPID.to_numpy()).all()

print(f"VAE validation set: {len(tab)} exposures; MSE in ({'1e-17 erg/s/cm2/A/arcsec2'})^2")
for kind in REGIMES + ["unassigned"]:
    v = tab.mse[tab.regime == kind]; p16, p50, p84 = np.percentile(v, [16, 50, 84])
    print(f"   {kind:10s} n={len(v):4d}  median {p50:.4f} (+{p84 - p50:.4f} -{p50 - p16:.4f}), mean {v.mean():.4f}")

# ---- bias / RMSE table: Delta = reconstructed - input, pairs with both measurements valid ----
def binned_median(x, y, nbins):
    edges = np.quantile(x, np.linspace(0, 1, nbins + 1)); idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, nbins - 1)
    return (np.array([np.median(x[idx == b]) for b in range(nbins)]), np.array([np.median(y[idx == b]) for b in range(nbins)]),
            np.array([(idx == b).sum() for b in range(nbins)]))
NB_BINS = {"dark": 10, "moon": 8, "twilight": 4}
rows = []
for k in FEAT_KEYS:
    for kind in REGIMES:
        t = tab[tab.regime == kind]; x, y = t[f"{k}|input"].to_numpy(), t[f"{k}|recon"].to_numpy()
        ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]; d = y - x
        top = x >= np.quantile(x, 0.9) if not IS_MAG[k] else x <= np.quantile(x, 0.1)      # brightest decile of the input
        bx, by, _ = binned_median(x, y, NB_BINS[kind])
        order = np.argsort(x); x_lo2 = np.delete(x, order[-2:]); d_lo2 = np.delete(d, order[-2:])   # drop the two largest inputs
        rows.append(dict(observable=k, regime=kind, n_total=len(t), n_valid=int(ok.sum()), bias=d.mean(), rmse=np.sqrt(np.mean(d ** 2)),
                         median_delta=np.median(d), median_input=np.median(x), p16_input=np.percentile(x, 16), p84_input=np.percentile(x, 84),
                         frac_negative_input=np.mean(x < 0) if not IS_MAG[k] else np.nan,
                         rel_bias_pct=100 * d.mean() / np.mean(x) if not IS_MAG[k] else 100 * (np.mean(10 ** (-0.4 * d)) - 1),
                         rel_rmse_pct=100 * np.sqrt(np.mean(d ** 2)) / np.mean(x) if not IS_MAG[k] else np.nan,
                         slope=np.polyfit(x, y, 1)[0], pearson_r=np.corrcoef(x, y)[0, 1],
                         bias_brightest_decile=d[top].mean(), binmed_delta_first=by[0] - bx[0], binmed_delta_last=by[-1] - bx[-1],
                         n_positive_input=int((x > 0).sum()), bias_positive_input=d[x > 0].mean(), rmse_positive_input=np.sqrt(np.mean(d[x > 0] ** 2)),
                         bias_without_top2=d_lo2.mean(), rmse_without_top2=np.sqrt(np.mean(d_lo2 ** 2)), slope_without_top2=np.polyfit(x_lo2, np.delete(y, order[-2:]), 1)[0]))
res = pd.DataFrame(rows); res.to_csv(f"{TABLES}/vae_recovery.csv", index=False)
with pd.option_context("display.width", 250, "display.float_format", "{:.4g}".format):
    print(res[["observable", "regime", "n_valid", "bias", "rmse", "rel_bias_pct", "rel_rmse_pct", "slope", "pearson_r",
               "bias_brightest_decile", "binmed_delta_last", "slope_without_top2", "frac_negative_input"]].to_string(index=False))

def fmt(v, mag):
    a = abs(v); nd = 3 if mag else 0 if a >= 100 else 1 if a >= 10 else 2 if a >= 1 else 3
    return f"${v:+.{nd}f}$" if round(a, nd) > 0 else f"${0:.{nd}f}$"
def fmt_rmse(v, mag):
    if mag: return f"{v:.3f}"
    nd = 0 if v >= 100 else 1 if v >= 10 else 2 if v >= 1 else 3
    return f"{v:.{nd}f}"
n_reg = {kind: int((tab.regime == kind).sum()) for kind in REGIMES}
lines = [r"\begin{table}[tbp]", r"\centering", r"\begin{tabular}{l rr rr rr}", r"\hline",
         " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{REGIME_LABEL[k]} ($N={n_reg[k]}$)}}" for k in REGIMES) + r" \\",
         "Observable & " + " & ".join(["Bias & RMSE"] * 3) + r" \\", r"\hline"]
for k in FEAT_KEYS:
    if k == "OI 5577": lines.append(r"\hline")
    cells = []
    for kind in REGIMES:
        r = res[(res.observable == k) & (res.regime == kind)].iloc[0]
        note = "" if r.n_valid == r.n_total else rf"\tablefootmark{{{int(r.n_valid)}}}"
        cells += [fmt(r.bias, IS_MAG[k]) + note, fmt_rmse(r.rmse, IS_MAG[k])]
    lines.append(f"{FEAT_TEX[k]} & " + " & ".join(cells) + r" \\")
lines += [r"\hline", r"\end{tabular}",
          r"\caption{Paired recovery of the ten sky observables by the shared InfoVAE on its validation exposures. "
          r"Each spectrum is encoded, its posterior mean is decoded, and the same measurement is applied to the input and to the reconstruction. "
          r"Bias is the mean of $\Delta = \mathrm{reconstructed} - \mathrm{input}$ and RMSE its root mean square. Broadband rows are in "
          r"mag\,arcsec$^{-2}$ (positive bias: reconstruction fainter); integrated intensities are in "
          r"$10^{-17}$\,erg\,s$^{-1}$\,cm$^{-2}$\,arcsec$^{-2}$ (positive bias: reconstruction stronger). All pairs have valid measurements"
          + ("" if (res.n_valid == res.n_total).all() else " except where a superscript gives the number of valid pairs") + r".}",
          r"\label{tab:vae_recovery}", r"\end{table}"]
open(f"{TABLES}/vae_recovery.tex", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- Fig. 4: Dark validation exposure nearest the Dark median MSE ----
dark = np.flatnonzero(regime_v == "dark"); med = np.median(mse[dark])
i = dark[np.argmin(np.abs(mse[dark] - med))]; x, r = X[i], R[i]; resid = x - r
print(f"\nFig. 4 example: VAE-val row {i}, EXPID {meta_v.EXPID.iloc[i]}, NIGHT {meta_v.NIGHT.iloc[i]}, OBSALT {meta_v.OBSALT.iloc[i]:.1f}; "
      f"MSE {mse[i]:.4f} (Dark median {med:.4f}); median |resid|/flux {np.median(np.abs(resid) / np.abs(x)):.3f}")
ZOOMS = [(4750, 5000), (8600, 8750)]
fig = plt.figure(figsize=(FIG_W, 0.92 * FIG_W))
gs = fig.add_gridspec(3, 2, height_ratios=[2.0, 1.5, 1.0], hspace=0.36, wspace=0.2)
ax0 = fig.add_subplot(gs[0, :]); axz = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]; ax3 = fig.add_subplot(gs[2, :], sharex=ax0)
ax0.plot(wl, x, color=C_MEAS, lw=0.5, label="Measured DESI sky (Dark validation exposure)")
ax0.plot(wl, r, color=C_VAE, lw=0.6, ls=DASH, label="InfoVAE reconstruction (decoded posterior mean)")
ax0.set_yscale("log"); ax0.set_ylim(0.1, 900); ax0.set_ylabel("Sky surface brightness\n(" + FLUX_UNIT + ")", fontsize=7)
for lo, hi in ZOOMS:
    for ax in (ax0, ax3): ax.axvspan(lo, hi, color="0.5", alpha=0.15, lw=0)
ax0.legend(loc="upper left", handlelength=2.6, borderaxespad=0.3)
plt.setp(ax0.get_xticklabels(), visible=False)
for ax, (lo, hi), lab in zip(axz, ZOOMS, "bc"):
    m_ = (wl >= lo) & (wl <= hi)
    ax.plot(wl[m_], x[m_], color=C_MEAS, lw=0.8); ax.plot(wl[m_], r[m_], color=C_VAE, lw=0.9, ls=DASH)
    ax.set_xlim(lo, hi); ax.set_xlabel("Wavelength (Å)"); minor(ax)
    panel_label(ax, f"({lab}) {lo}–{hi} Å")
    ax.set_ylim(None, ax.get_ylim()[1] + 0.18 * np.ptp(ax.get_ylim()))
axz[0].set_ylabel("Surface brightness\n(same units)", fontsize=7)
ax3.axhline(0, color=C_GUIDE, lw=0.6, ls=GUIDE_LS); ax3.plot(wl, resid, color=C_MEAS, lw=0.4)
lim = 1.05 * np.percentile(np.abs(resid), 99.9); ax3.set_ylim(-lim, lim); ax3.set_xlim(3550, 9900)
n_clip = int((np.abs(resid) > lim).sum())
ax3.set_xlabel("Wavelength (Å)"); ax3.set_ylabel("Measured −\nreconstructed", fontsize=7)
panel_label(ax3, "(d)", x=0.012); panel_label(ax0, "(a)", x=0.965)
ax3.text(0.5, 0.93, f"MSE = {mse[i]:.4f}", ha="center", va="top", transform=ax3.transAxes, fontsize=7, color="0.2",
         bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
minor(ax3); ax0.xaxis.set_minor_locator(AutoMinorLocator())
print(f"   residual panel limits ±{lim:.2f}; {n_clip} of {len(resid)} pixels beyond them")
save_fig(fig, "fig04_vae_reconstruction"); plt.close(fig)

# ---- Fig. 5: paired reconstruction residual, 5 observables x 3 regimes; one residual scale per observable row ----
ROWS5 = ["g", "z", "OI 5577", "OH", "O2(0-1)"]
C_VAE_DARK = "#8E3A6B"
def robust_limits(v):
    """Full range, unless an extreme tail would compress the panel (tail longer than 1.5x the 5-95%
    range): then stop 40% of that range beyond the 5th/95th percentile; points left out get boundary markers."""
    lo, hi = v.min(), v.max(); p5, p95 = np.percentile(v, [5, 95]); core = p95 - p5
    if p5 - lo > 1.5 * core: lo = p5 - 0.4 * core
    if hi - p95 > 1.5 * core: hi = p95 + 0.4 * core
    pad = 0.04 * (hi - lo)
    return lo - pad, hi + pad
def pairs5(k, kind):
    t = tab[tab.regime == kind]; xx, yy = t[f"{k}|input"].to_numpy(), t[f"{k}|recon"].to_numpy(); ok = np.isfinite(xx) & np.isfinite(yy)
    return xx[ok], yy[ok] - xx[ok]
# layout in inches: a photometry block (g, z) and an airglow block, each with its own axis labels
RH, GAP_ROW, GAP_BLOCK, M_TOP, M_BOT, M_LEFT, M_RIGHT, GAP_COL = 0.92, 0.25, 0.54, 0.47, 0.43, 0.80, 0.09, 0.10
BLOCKS = [["g", "z"], ["OI 5577", "OH", "O2(0-1)"]]; assert sum(BLOCKS, []) == ROWS5
FH = M_TOP + len(ROWS5) * RH + (len(ROWS5) - 2) * GAP_ROW + GAP_BLOCK + M_BOT; PW = (FIG_W - M_LEFT - M_RIGHT - 2 * GAP_COL) / 3
fig = plt.figure(figsize=(FIG_W, FH)); axes = {}; y = FH - M_TOP
for blk in BLOCKS:
    for k in blk:
        y -= RH
        for b in range(3):
            axes[k, b] = fig.add_axes([(M_LEFT + b * (PW + GAP_COL)) / FIG_W, y / FH, PW / FIG_W, RH / FH], sharey=axes[k, 0] if b else None)
            if b: axes[k, b].tick_params(labelleft=False)
        y -= GAP_ROW
    y -= GAP_BLOCK - GAP_ROW
print("\nFig. 5 (residual = reconstruction - measured); the RMSEs of tables/vae_recovery are computed from every valid pair, plotted or not")
for a, k in enumerate(ROWS5):
    # one symmetric residual scale per row: 1.12 x the largest 98th percentile of |residual| among the three regimes
    ylim = 1.12 * max(np.percentile(np.abs(pairs5(k, kind)[1]), 98) for kind in REGIMES)
    for b, kind in enumerate(REGIMES):
        ax = axes[k, b]; xx, dd = pairs5(k, kind)
        lo, hi = robust_limits(xx)
        left, right, up, down = xx < lo, xx > hi, dd > ylim, dd < -ylim; out = left | right | up | down
        ax.axhline(0, color=C_GUIDE, lw=0.7, ls=GUIDE_LS, zorder=1)
        ax.scatter(xx, dd, s=3 if kind != "twilight" else 6, color=C_VAE, alpha=0.3 if kind != "twilight" else 0.55, lw=0, rasterized=True, zorder=2)
        bx, by, bn = binned_median(xx, dd, NB_BINS[kind])
        ax.plot(bx, by, color=C_VAE_DARK, lw=0.8, marker="s", ms=3.2, mfc=C_VAE_DARK, mec="white", mew=0.4, zorder=4)
        ax.set_xlim((hi, lo) if IS_MAG[k] else (lo, hi)); ax.set_ylim(-ylim, ylim)      # magnitudes decrease to the right (caption)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4)); ax.yaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True)); minor(ax)
        ax.set_xticks([v for v in ax.get_xticks() if lo + 0.06 * (hi - lo) <= v <= hi - 0.06 * (hi - lo)])    # no labels at the panel edges
        r_ = res[(res.observable == k) & (res.regime == kind)].iloc[0]
        assert r_.n_valid == len(xx) and np.isclose(r_.rmse, np.sqrt(np.mean(dd ** 2)))                    # RMSE of every valid pair, plotted or not
        box = dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.2)
        if b == 0:      # one observable label per row
            ax.text(0.035, 0.94, f"{FEAT_LABEL[k]} band" if IS_MAG[k] else FEAT_LABEL[k], transform=ax.transAxes, ha="left", va="top", fontsize=7, color="0.1", zorder=6, bbox=box)
        if out.any():
            ax.text(0.965, 0.06, f"{out.sum()} off scale", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.3, color="0.3", zorder=6, bbox=box)
            o = np.flatnonzero(out); o = o[np.argsort(xx[o])]
            print(f"   {k} / {kind}: {out.sum()} of {len(xx)} pairs beyond the plotted range (x [{lo:.4g}, {hi:.4g}], residual ±{ylim:.3g}), counted in the panel "
                  f"and included in the RMSE: left {left.sum()}, right {right.sum()}, above {up.sum()}, below {down.sum()}; "
                  f"(measured, residual) = " + ", ".join(f"({xx[i]:.4g}, {dd[i]:+.3g})" for i in o[:8]) + (" ..." if len(o) > 8 else ""))
        if a == 0: ax.set_title(f"{REGIME_LABEL[kind]} ($N$ = {len(xx)})", pad=4)
handles = [Line2D([], [], ls="none", marker="o", ms=3, color=C_VAE, alpha=0.6, label="Individual exposure"),
           Line2D([], [], color=C_VAE_DARK, lw=0.8, marker="s", ms=4, mfc=C_VAE_DARK, mec="white", mew=0.4, label="Binned median residual")]
xc = (M_LEFT + 1.5 * PW + GAP_COL) / FIG_W
fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(xc, 1.0), columnspacing=2.2, handletextpad=0.4, fontsize=7.5)
for blk, xlab, ylab in ((BLOCKS[0], f"Measured sky brightness ({MAG_UNIT})", "Reconstructed − measured (mag)"),
                        (BLOCKS[1], f"Measured integrated intensity ({INT_UNIT})", "Reconstructed − measured intensity")):
    p_top, p_bot = axes[blk[0], 0].get_position(), axes[blk[-1], 0].get_position()
    fig.text(xc, p_bot.y0 - 0.36 / FH, xlab, ha="center", va="bottom", fontsize=8)
    fig.text(0.012, 0.5 * (p_top.y1 + p_bot.y0), ylab, rotation=90, ha="left", va="center", fontsize=8)
save_fig(fig, "fig05_vae_feature_recovery"); plt.close(fig)
print("bins per regime:", NB_BINS, "| intensity unit:", INT_UNIT)
print("DONE s2_vae")
