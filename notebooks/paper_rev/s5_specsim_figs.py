# Step 2 (SpecSim figures) from the caches written by s5_specsim_run.py:
#   Fig. 11 : wavelength-resolved simulated target S/N for one Dark exposure (b, r, z) under the
#             measured sky, the static SpecSim dark template and 64 Dark-LDM draws
#   Fig. 12 : camera-integrated exposure-time ratio f = (S/N measured sky / S/N model sky)^2 for the
#             849 Dark LDM validation exposures
#   tables/specsim_dark.csv, specsim_summary.txt
from rev_common import *
out = []
def say(s=""):
    print(s, flush=True); out.append(s)

R = np.load(f"{CACHE}/specsim_dark.npz"); C = np.load(f"{CACHE}/specsim_curves.npz")
CAMS = [str(c) for c in R["cams"]]; snr_t, snr_r, snr_g = R["snr_template"], R["snr_real"], R["snr_gen"]
N, K = snr_g.shape[:2]; c_ldm = REGIME_COLORS["dark"]
f_t = (snr_r / snr_t) ** 2                                   # (N, 3) static template
f_g_all = (snr_r[:, None, :] / snr_g) ** 2                   # (N, K, 3) every draw
f_g = np.nanmedian(f_g_all, axis=1)                          # (N, 3) median over the draws within each exposure
say(f"== SpecSim, Dark: {N} LDM validation exposures, {K} LDM draws each (seed {int(R['seed'])}); {N * (K + 2):,} simulations ==")
say(f"   fixed per exposure: source (SpecSim default, flat 22 AB mag point source), instrument, recorded EXPTIME "
    f"({np.median(R['exptime']):.0f} s median, {R['exptime'].min():.0f}-{R['exptime'].max():.0f}) and AIRMASS ({np.median(R['airmass']):.2f} median, "
    f"{R['airmass'].min():.2f}-{R['airmass'].max():.2f}); non-finite S/N: template {int((~np.isfinite(snr_t)).sum())}, measured {int((~np.isfinite(snr_r)).sum())}, draws {int((~np.isfinite(snr_g)).sum())}")
say("   camera S/N = sqrt(sum_i S_i^2 / V_i) over the unsmoothed wavelength bins; f = (S/N with measured sky / S/N with model sky)^2")

rows = []
for j, cam in enumerate(CAMS):
    ft, fg = f_t[:, j], f_g[:, j]
    lo16, hi84 = np.nanpercentile(snr_g[:, :, j], [16, 84], axis=1); lo2, hi97 = np.nanpercentile(snr_g[:, :, j], [2.5, 97.5], axis=1)
    rows.append(dict(camera=cam, template_median=np.median(ft), template_p16=np.percentile(ft, 16), template_p84=np.percentile(ft, 84),
                     template_frac_f_gt_1=np.mean(ft > 1), template_frac_off_20pct=np.mean(np.abs(np.log10(ft)) > np.log10(1.2)),
                     ldm_median=np.median(fg), ldm_p16=np.percentile(fg, 16), ldm_p84=np.percentile(fg, 84),
                     ldm_frac_f_gt_1=np.mean(fg > 1), ldm_frac_off_20pct=np.mean(np.abs(np.log10(fg)) > np.log10(1.2)),
                     width_ratio_ldm_over_template=(np.percentile(fg, 84) - np.percentile(fg, 16)) / (np.percentile(ft, 84) - np.percentile(ft, 16)),
                     ldm_all_draws_median=np.nanmedian(f_g_all[:, :, j]),
                     cov68=np.mean((snr_r[:, j] >= lo16) & (snr_r[:, j] <= hi84)), cov68_expected=expected_coverage(K, 0.68),
                     cov95=np.mean((snr_r[:, j] >= lo2) & (snr_r[:, j] <= hi97)), cov95_expected=expected_coverage(K, 0.95)))
tab = pd.DataFrame(rows); tab.to_csv(f"{TABLES}/specsim_dark.csv", index=False)
for r in tab.itertuples():
    say(f"   {r.camera}: static template f median {r.template_median:.3f} (16-84% {r.template_p16:.3f}-{r.template_p84:.3f}; f > 1 in {100 * r.template_frac_f_gt_1:.0f}%, "
        f"|f| off by > 20% in {100 * r.template_frac_off_20pct:.1f}%) | Dark LDM per-exposure median f: median {r.ldm_median:.3f} "
        f"(16-84% {r.ldm_p16:.3f}-{r.ldm_p84:.3f}; f > 1 in {100 * r.ldm_frac_f_gt_1:.0f}%, off by > 20% in {100 * r.ldm_frac_off_20pct:.1f}%); "
        f"16-84% width ratio LDM/template {r.width_ratio_ldm_over_template:.2f}")
    say(f"      measured-sky S/N inside the 16-84% range of the {K} draws' S/N: {100 * r.cov68:.1f}% of {N} exposures (expected {100 * r.cov68_expected:.1f}% "
        f"for exchangeable draws); inside 2.5-97.5%: {100 * r.cov95:.1f}% (expected {100 * r.cov95_expected:.1f}%)")
say("   cross-check [draft: template 1.176 / 1.168 / 1.074, desisky 1.007 / 0.999 / 0.995, 16-84% coverage 73.6% / 64.9% / 63.1% for b / r / z]")

# ---- Fig. 12: distribution of f over the exposures ----
allf = np.log10(np.r_[f_t.ravel(), f_g.ravel()]); lo, hi = np.percentile(allf, [0.5, 99.5])
lo, hi = np.floor(lo * 20) / 20, np.ceil(hi * 20) / 20; edges = np.linspace(lo, hi, 37)
say(f"   Fig. 12 histogram range [{lo:.2f}, {hi:.2f}] in log10 f ({len(edges) - 1} bins); values outside: template {int(((np.log10(f_t) < lo) | (np.log10(f_t) > hi)).sum())}, "
    f"LDM {int(((np.log10(f_g) < lo) | (np.log10(f_g) > hi)).sum())} of {f_t.size} each")
fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 0.40 * FIG_W), sharey=True)
F_TICKS = [0.7, 0.8, 1.0, 1.25, 1.5, 2.0]
for j, (ax, cam) in enumerate(zip(axes, CAMS)):
    ht = np.histogram(np.log10(f_t[:, j]), bins=edges)[0]; hg = np.histogram(np.log10(f_g[:, j]), bins=edges)[0]
    ax.stairs(ht, edges, fill=True, color=C_SPECSIM, alpha=0.22, lw=0, zorder=1); ax.stairs(ht, edges, color=C_SPECSIM, lw=1.0, ls=DASHDOT, zorder=2)
    ax.stairs(hg, edges, color=c_ldm, lw=1.15, zorder=3)
    ax.axvline(0, color=C_GUIDE, lw=0.8, ls=GUIDE_LS, zorder=0)
    ax.set_xlim(lo, hi); ax.set_xlabel(r"$\log_{10} f$"); minor(ax); ax.set_xticks([t for t in (-0.2, -0.1, 0.0, 0.1, 0.2) if lo < t < hi])
    top = ax.secondary_xaxis("top", functions=(lambda x: 10 ** x, lambda f: np.log10(np.clip(f, 1e-6, None))))
    top.set_xticks([t for t in F_TICKS if lo <= np.log10(t) <= hi]); top.set_xticklabels([f"{t:g}" for t in F_TICKS if lo <= np.log10(t) <= hi])
    top.tick_params(labelsize=6.5); top.minorticks_off()
    if j == 1: top.set_xlabel("$f$ (exposure-time ratio)", fontsize=7.5, labelpad=3)
    ax.text(0.96, 0.95, f"{cam} camera", transform=ax.transAxes, ha="right", va="top", fontsize=8)
    ax.text(0.96, 0.82, f"median $f$ = {np.median(f_t[:, j]):.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=C_SPECSIM)
    ax.text(0.96, 0.72, f"median $f$ = {np.median(f_g[:, j]):.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=c_ldm)
axes[0].set_ylabel(f"Dark exposures (of {N})"); y1 = max(ax.get_ylim()[1] for ax in axes); axes[0].set_ylim(0, 1.05 * y1)
handles = [Patch(facecolor=matplotlib.colors.to_rgba(C_SPECSIM, 0.22), edgecolor=C_SPECSIM, lw=1.0, ls=DASHDOT, label="static SpecSim dark-sky template"),
           Line2D([], [], color=c_ldm, lw=1.3, label=f"Dark LDM, median over {K} draws within each exposure"),
           Line2D([], [], color=C_GUIDE, lw=0.8, ls=GUIDE_LS, label="$f$ = 1")]
fig.subplots_adjust(wspace=0.07, top=0.74, bottom=0.17, left=0.085, right=0.985)
fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.535, 1.0), columnspacing=1.6, handlelength=2.4, fontsize=7.2)
save_fig(fig, "fig12_exposure_time_ratio"); plt.close(fig)

# ---- Fig. 11: one exposure, wavelength-resolved ----
I = int(C["val_row"]); SMOOTH_A = 100.0
def running_median(y, n): return pd.Series(y).rolling(n, center=True, min_periods=1).median().to_numpy()
say(f"\n== Fig. 11: Dark validation row {I}, EXPID {int(C['expid'])}, NIGHT {int(C['night'])}, t = {float(C['exptime']):.0f} s, airmass {float(C['airmass']):.2f}, "
    f"OBSALT {float(C['obsalt']):.1f}   [draft Fig. 21: row 822, EXPID 84634, NIGHT 20210413, t = 692 s, airmass 1.21] ==")
say(f"   camera-integrated f for this exposure: template {np.round(f_t[I], 3).tolist()}, LDM median {np.round(f_g[I], 3).tolist()} (b, r, z); "
    f"percentile rank of its template f in the sample: {[int(round(100 * np.mean(f_t[:, j] <= f_t[I, j]))) for j in range(3)]}")
fig, axes = plt.subplots(2, 3, figsize=(FIG_W, 0.62 * FIG_W), sharex="col", gridspec_kw=dict(height_ratios=[1.15, 1.0], hspace=0.07, wspace=0.27))
for j, cam in enumerate(CAMS):
    w, s_r, s_t, s_g = C[f"wl_{cam}"], C[f"real_{cam}"], C[f"tmpl_{cam}"], C[f"gen_{cam}"]
    dw = float(np.median(np.diff(w))); n = int(round(SMOOTH_A / dw))
    # the curves were recomputed for the plot: their unsmoothed quadrature sums must reproduce the cached camera S/N
    assert np.isclose(np.sqrt(np.sum(s_r ** 2)), snr_r[I, j], rtol=1e-6) and np.isclose(np.sqrt(np.sum(s_t ** 2)), snr_t[I, j], rtol=1e-6)
    ax = axes[0, j]
    g16, g50, g84 = (running_median(v, n) for v in np.percentile(s_g, [16, 50, 84], axis=0))
    ax.fill_between(w, g16, g84, color=c_ldm, alpha=0.30, lw=0, zorder=1)
    ax.plot(w, running_median(s_r, n), color=C_MEAS, lw=1.1, zorder=3)
    ax.plot(w, running_median(s_t, n), color=C_SPECSIM, lw=1.1, ls=DASHDOT, zorder=2)
    ax.plot(w, g50, color=c_ldm, lw=1.1, ls=DASH, zorder=4)
    ax.set_title(f"${cam}$ camera", pad=4, fontsize=8.5); ax.set_ylim(0, None); minor(ax)
    ax = axes[1, j]
    ok = s_r > 0
    with np.errstate(divide="ignore", invalid="ignore"): r_t, r_g = s_t[ok] / s_r[ok], s_g[:, ok] / s_r[ok]
    q16, q50, q84 = (running_median(v, n) for v in np.percentile(r_g, [16, 50, 84], axis=0)); rt = running_median(r_t, n)
    ax.axhline(1, color=C_GUIDE, lw=0.8, ls=GUIDE_LS, zorder=0)
    ax.fill_between(w[ok], q16, q84, color=c_ldm, alpha=0.30, lw=0, zorder=1)
    ax.plot(w[ok], rt, color=C_SPECSIM, lw=1.1, ls=DASHDOT, zorder=2); ax.plot(w[ok], q50, color=c_ldm, lw=1.1, ls=DASH, zorder=3)
    ax.set_xlabel("Wavelength (Å)"); ax.set_xlim(w.min(), w.max()); minor(ax)
    ax.text(0.04, 0.95, f"$f_{{\\rm SpecSim}}$ = {f_t[I, j]:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=7, color=C_SPECSIM)
    ax.text(0.96, 0.95, f"$f_{{\\rm LDM}}$ = {f_g[I, j]:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=c_ldm)
    hw = 0.5 * (q84 - q16)
    say(f"   {cam}: bin width {dw:.2f} A, running median over {n} bins = {n * dw:.0f} A; {int((~ok).sum())} bins with zero measured-sky S/N excluded from the ratio; "
        f"template/measured S/N ratio median {np.median(rt):.3f} (min {rt.min():.3f} at {w[ok][np.argmin(rt)]:.0f} A, max {rt.max():.3f} at {w[ok][np.argmax(rt)]:.0f} A); "
        f"LDM-median/measured ratio median {np.median(q50):.3f} (range {q50.min():.3f}-{q50.max():.3f}); 16-84% half-width median {100 * np.median(hw):.1f}%, "
        f"max {100 * hw.max():.1f}% at {w[ok][np.argmax(hw)]:.0f} A")
axes[0, 0].set_ylabel("Simulated target S/N\nper wavelength bin"); axes[1, 0].set_ylabel("S/N relative to\nmeasured-sky S/N")
lo = min(ax.get_ylim()[0] for ax in axes[1]); hi = max(ax.get_ylim()[1] for ax in axes[1]); hi += 0.22 * (hi - lo)
for ax in axes[1]: ax.set_ylim(lo, hi)
handles = [Line2D([], [], color=C_MEAS, lw=1.1, label="measured DESI sky"),
           Line2D([], [], color=C_SPECSIM, lw=1.1, ls=DASHDOT, label="static SpecSim dark-sky template"),
           Line2D([], [], color=c_ldm, lw=1.1, ls=DASH, label=f"Dark LDM, median of {s_g.shape[0]} draws"),
           Patch(facecolor=c_ldm, alpha=0.30, lw=0, label="Dark LDM, 16th–84th percentile of the draws")]
fig.subplots_adjust(top=0.845, bottom=0.11, left=0.10, right=0.985)
fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.54, 1.0), columnspacing=1.8, handlelength=2.6, fontsize=7.2)
save_fig(fig, "fig11_snr_one_exposure"); plt.close(fig)
open(f"{TABLES}/specsim_summary.txt", "w").write("\n".join(out) + "\n")
print("DONE s5_specsim_figs")
