# Check of the last Twilight bin of Fig. 8 (summed OH against Sun altitude): individual integrated
# intensities, bin mean against bin median, and the continuum subtraction of the most extreme exposures.
# Outputs: tables/twilight_oh_last_bin.{csv,txt}, figs/aux_twilight_oh_last_bin.
from rev_common import *
from desisky.data._spectral import LINE_BANDS
out = []
def say(s=""):
    print(s, flush=True); out.append(s)

meta_v, flux_v, _, _ = regime_split("twilight")
E = np.load(f"{CACHE}/ens_twilight.npz"); assert (E["expid"] == meta_v.EXPID.to_numpy()).all()
A = measure_airglow_intensities(wl, flux_v); OH_BANDS = [c for c in A.columns if c.startswith("OH(")]
assert np.allclose(A["OH"], E["obs"][:, FI["OH"]], equal_nan=True)
gen = E["draws"][:, :, FI["OH"]]                                   # (93, 100)
NB = 5; x = meta_v.SUNALT.to_numpy(float)
edges = np.quantile(x, np.linspace(0, 1, NB + 1)); idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, NB - 1)

def fit_cont(spec, cfg):
    c = ((wl >= cfg["cont1"][0]) & (wl <= cfg["cont1"][1])) | ((wl >= cfg["cont2"][0]) & (wl <= cfg["cont2"][1]))
    return np.polyfit(wl[c], spec[c], 1)
width = {b: LINE_BANDS[b]["band"][1] - LINE_BANDS[b]["band"][0] for b in OH_BANDS}
cont_level = np.array([[np.polyval(fit_cont(s, LINE_BANDS[b]), np.mean(LINE_BANDS[b]["band"])) for b in OH_BANDS] for s in flux_v])   # (93, 4)
# mean continuum-subtracted surface brightness in the bands as a fraction of the fitted continuum (negative = net absorption)
frac = A[OH_BANDS].to_numpy() / (cont_level * np.array([width[b] for b in OH_BANDS]))

say(f"== Twilight LDM validation exposures: summed OH = {' + '.join(OH_BANDS)}; unit {'1e-17 erg/s/cm2/arcsec2'} ==")
say("   continuum windows: " + "; ".join(f"{b} band {LINE_BANDS[b]['band']}, cont {LINE_BANDS[b]['cont1']} + {LINE_BANDS[b]['cont2']}" for b in OH_BANDS))
say(f"   {NB} equal-population SUNALT bins, edges {np.round(edges, 2).tolist()}")
say(f"   {'bin':>3} {'N':>3} {'SUNALT':>15} | measured: {'mean':>7} {'median':>7} {'p16':>7} {'p84':>7} {'min':>7} {'max':>7} {'N<0':>4} | "
    f"LDM (100 draws): {'mean':>7} {'median':>7} | fitted continuum at 6935 A, median")
for b in range(NB):
    s = idx == b; v = A["OH"].to_numpy()[s]; g = gen[s].ravel()
    say(f"   {b + 1:>3} {s.sum():>3} {x[s].min():>7.2f}-{x[s].max():<7.2f} |           {v.mean():>7.0f} {np.median(v):>7.0f} {np.percentile(v, 16):>7.0f} {np.percentile(v, 84):>7.0f} "
        f"{v.min():>7.0f} {v.max():>7.0f} {(v < 0).sum():>4d} |                  {np.nanmean(g):>7.0f} {np.nanmedian(g):>7.0f} | {np.median(cont_level[s, 1]):.2f}")
say("   measured intensity per OH band, bin mean / bin median (number negative):")
for b in range(NB):
    s = idx == b
    say(f"      bin {b + 1}: " + "; ".join(f"{c} {A[c][s].mean():.0f} / {A[c][s].median():.0f} ({int((A[c][s] < 0).sum())})" for c in OH_BANDS))

last = np.flatnonzero(idx == NB - 1); last = last[np.argsort(x[last])]
T = pd.DataFrame({"EXPID": meta_v.EXPID.to_numpy()[last], "NIGHT": meta_v.NIGHT.to_numpy()[last], "SUNALT": x[last], "SUNSEP": meta_v.SUNSEP.to_numpy()[last],
                  "OBSALT": meta_v.OBSALT.to_numpy()[last], "g": E["obs"][last, FI["g"]], "OH": A["OH"].to_numpy()[last],
                  **{c: A[c].to_numpy()[last] for c in OH_BANDS}, "cont_6935": cont_level[last, 1],
                  **{f"frac_{c}": frac[last, j] for j, c in enumerate(OH_BANDS)},
                  "LDM_OH_median": np.nanmedian(gen[last], axis=1), "LDM_OH_p16": np.nanpercentile(gen[last], 16, axis=1), "LDM_OH_p84": np.nanpercentile(gen[last], 84, axis=1)})
T.to_csv(f"{TABLES}/twilight_oh_last_bin.csv", index=False)
with pd.option_context("display.width", 260, "display.float_format", "{:.3g}".format):
    say(f"\n   last bin, {len(last)} exposures ordered by Sun altitude (frac = band integral / (fitted continuum x band width)):")
    say("   " + T.to_string(index=False).replace("\n", "\n   "))
v = T.OH.to_numpy(); order = np.argsort(v)
say(f"\n   last-bin measured OH: mean {v.mean():.0f}, median {np.median(v):.0f}; negative in {(v < 0).sum()} of {len(v)}; "
    f"mean without the lowest 1 / 2 / 3 exposures: {np.delete(v, order[:1]).mean():.0f} / {np.delete(v, order[:2]).mean():.0f} / {np.delete(v, order[:3]).mean():.0f}; "
    f"sum of the three lowest {v[order[:3]].sum():.0f} against the sum of the rest {np.delete(v, order[:3]).sum():.0f}")
allv = A["OH"].to_numpy(); c7 = cont_level[:, 1]
say(f"   all {len(allv)} Twilight validation exposures: OH negative in {(allv < 0).sum()}; Spearman correlation of summed OH with the fitted 6935 A continuum "
    f"{pd.Series(allv).corr(pd.Series(c7), method='spearman'):+.2f}; with SUNALT {pd.Series(allv).corr(pd.Series(x), method='spearman'):+.2f}")
bright = c7 >= np.percentile(c7, 80)
say("   band integral as a fraction of continuum x width, median over the brightest-continuum fifth (N = %d) / the rest: " % bright.sum() +
    "; ".join(f"{c} {np.median(frac[bright, j]):+.3f} / {np.median(frac[~bright, j]):+.3f}" for j, c in enumerate(OH_BANDS)))
# how the mean of the brightest-continuum exposures splits between the four bands
say("   mean intensity per band in the brightest-continuum fifth: " + "; ".join(f"{c} {A[c][bright].mean():.0f}" for c in OH_BANDS) +
    f"; summed {allv[bright].mean():.0f}  |  rest: " + "; ".join(f"{c} {A[c][~bright].mean():.0f}" for c in OH_BANDS) + f"; summed {allv[~bright].mean():.0f}")

# ---- figure: (a) every exposure against Sun altitude with bin mean and median, (b, c) lowest-OH exposure and a faint-twilight exposure ----
c_tw = REGIME_COLORS["twilight"]
fig = plt.figure(figsize=(FIG_W, 0.86 * FIG_W)); gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 1, 1], hspace=0.42)
ax = fig.add_subplot(gs[0])
xc = np.array([x[idx == b].mean() for b in range(NB)])
for e in edges[1:-1]: ax.axvline(e, color="0.85", lw=0.5, zorder=0)
ax.axhline(0, color=C_GUIDE, lw=0.7, ls=GUIDE_LS, zorder=0)
ax.scatter(x, allv, s=7, color="0.55", lw=0, zorder=2)
ax.plot(xc, [allv[idx == b].mean() for b in range(NB)], color=C_MEAS, marker="o", ms=3.5, lw=1.0, zorder=4)
ax.plot(xc, [np.median(allv[idx == b]) for b in range(NB)], color=C_MEAS, marker="D", mfc="white", ms=3.5, lw=0.8, ls=DASH, zorder=4)
ax.plot(xc, [np.nanmean(gen[idx == b]) for b in range(NB)], color=c_tw, marker="s", ms=3.2, lw=1.0, ls=DASH, zorder=3)
ax.set_xlabel("Sun altitude (deg)"); ax.set_ylabel(f"Summed OH\n({INT_UNIT})", fontsize=7); minor(ax)
ax.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3, color="0.55", label="measured, one exposure"),
                   Line2D([], [], color=C_MEAS, marker="o", ms=3.5, label="measured, bin mean"),
                   Line2D([], [], color=C_MEAS, marker="D", mfc="white", ms=3.5, ls=DASH, label="measured, bin median"),
                   Line2D([], [], color=c_tw, marker="s", ms=3.2, ls=DASH, label="Twilight LDM, bin mean (100 draws per exposure)")],
          loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.8, columnspacing=1.5)
panel_label(ax, "(a)", x=0.012)
i_low = int(np.argmin(allv)); faint = np.flatnonzero(idx == 0); i_ref = int(faint[np.argsort(allv[faint])[len(faint) // 2]])
for n, (i, lab) in enumerate(((i_low, "lowest summed OH"), (i_ref, "median summed OH of the first bin"))):
    ax = fig.add_subplot(gs[n + 1]); w = (wl >= 6380) & (wl <= 8650); s = flux_v[i]
    ax.plot(wl[w], s[w], color=C_MEAS, lw=0.45, zorder=3)
    for b in OH_BANDS:
        cfg = LINE_BANDS[b]; bw = (wl >= cfg["band"][0]) & (wl <= cfg["band"][1])
        ax.axvspan(*cfg["band"], color="0.5", alpha=0.13, lw=0, zorder=0)
        ax.plot(wl[bw], np.polyval(fit_cont(s, cfg), wl[bw]), color=C_VAE, lw=1.0, zorder=4)
        for cw in (cfg["cont1"], cfg["cont2"]): ax.axvspan(*cw, color=C_VAE, alpha=0.35, lw=0, zorder=1)
    ax.set_xlim(6380, 8650); ax.set_yscale("log"); ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.set_ylabel("Surface brightness", fontsize=7)
    panel_label(ax, f"({'bc'[n]}) EXPID {int(meta_v.EXPID.iloc[i])}, Sun altitude {x[i]:.1f}°, summed OH {allv[i]:.0f} ({lab})", x=0.012, y=0.96, fontsize=6.8)
    y0, y1 = ax.get_ylim(); ax.set_ylim(y0, y1 * (y1 / y0) ** 0.22)
    say(f"   panel ({'bc'[n]}): EXPID {int(meta_v.EXPID.iloc[i])}, NIGHT {int(meta_v.NIGHT.iloc[i])}, SUNALT {x[i]:.2f}, summed OH {allv[i]:.0f}; per band " +
        "; ".join(f"{c} {A[c].iloc[i]:.0f} (frac {frac[i, j]:+.3f})" for j, c in enumerate(OH_BANDS)))
ax.set_xlabel("Wavelength (Å)\n" + "gray: OH integration bands; pink: continuum windows and the fitted linear continuum", fontsize=7)
save_fig(fig, "aux_twilight_oh_last_bin"); plt.close(fig)
open(f"{TABLES}/twilight_oh_last_bin.txt", "w").write("\n".join(out) + "\n")
print("DONE s3b_twilight_oh")
