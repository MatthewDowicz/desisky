# Check behind Fig. A1. In the DR1 VAC file the FLUX rows of 2021 June and 2022 February are not
# paired with their METADATA rows: the spectra are a permutation of the exposures within each of
# those months. A "dark-time" selection on the metadata therefore returns moonlit/twilight spectra
# for those months, which is what the June 2021 "blue excess" of the draft's Fig. 1 shows.
# This script (1) documents the mismatch, (2) re-pairs spectra and exposures by their g, r, z
# photometry, (3) confirms the re-pairing against the Loa spectra of the same EXPIDs, and
# (4) redoes the June 4-12 comparison with correctly paired spectra.
from rev_common import *
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree
from desisky.data import SkySpecVAC
out = []
def say(s=""):
    print(s, flush=True); out.append(s)

wl_v, flux_v, mv = SkySpecVAC(download=True, exclude_known_bad=False).load()
assert np.allclose(wl_v, wl)
mv = mv.reset_index(drop=True); night = mv.NIGHT.to_numpy().astype(int); ym = night // 100
syn = compute_broadband_mags(wl_v, flux_v)[:, 1:]                         # g, r, z measured on the stored spectrum of each row
cat = mv[["SKY_MAG_G_SPEC", "SKY_MAG_R_SPEC", "SKY_MAG_Z_SPEC"]].to_numpy()   # g, r, z stored in the row's metadata
bad = np.abs(syn - cat).max(axis=1) > 0.01
say(f"DR1 VAC: {len(mv):,} rows, nights {night.min()}-{night.max()}")
say("rows whose stored spectrum does not reproduce the row's catalogued g, r, z (|diff| > 0.01 mag), by month:")
tab = pd.DataFrame({"month": ym, "bad": bad}).groupby("month").bad.agg(n_rows="size", n_mismatched="sum")
say("   " + tab[tab.n_mismatched > 0].to_string().replace("\n", "\n   "))
say(f"   all other months: {int(tab[tab.n_mismatched == 0].n_rows.sum()):,} rows, 0 mismatched")
BAD_MONTHS = tab.index[tab.n_mismatched > 0].tolist()

# ---- re-pair within each affected month: spectrum j belongs to the row whose catalogued (g, r, z) it reproduces ----
src = np.arange(len(mv))                       # src[i] = FLUX row that belongs to METADATA row i
for month in BAD_MONTHS:
    rows = np.flatnonzero(ym == month)
    d, j = cKDTree(syn[rows]).query(cat[rows], k=2)
    assert d[:, 0].max() < 2e-3 and len(set(j[:, 0])) == len(rows), f"{month}: re-pairing is not one-to-one"
    src[rows] = rows[j[:, 0]]
    say(f"{month}: {len(rows)} rows re-paired one-to-one within the month; worst match distance {d[:, 0].max():.1e} mag, "
        f"smallest distance to the second-best candidate {d[:, 1].min():.3f} mag; {int((src[rows] != rows).sum())} rows change spectrum")
flux_fix = flux_v[src]

# ---- independent confirmation: the Loa spectrum of the same EXPID ----
row_loa = pd.Series(np.arange(len(meta_train)), index=meta_train.EXPID.to_numpy())
for month in BAD_MONTHS:
    rows = np.flatnonzero((ym == month) & mv.EXPID.isin(meta_train.EXPID).to_numpy())
    loa = rows_to_flux(row_loa[mv.EXPID.iloc[rows]].to_numpy())
    cont = (wl > 4000) & (wl < 5500)
    for name, f in (("as stored", flux_v[rows]), ("re-paired", flux_fix[rows])):
        r = np.median(f[:, cont], axis=1) / np.median(loa[:, cont], axis=1)
        say(f"{month}: DR1 / Loa median 4000-5500 A flux for the same EXPID ({len(rows)} exposures), {name}: "
            f"median {np.median(r):.3f}, 16-84% [{np.percentile(r, 16):.3f}, {np.percentile(r, 84):.3f}], "
            f"within 5% of unity {100 * np.mean(np.abs(r - 1) < 0.05):.0f}%")

# ---- June 4-12 comparison, dark-time selection, before and after re-pairing ----
dark = ((mv.SUNALT < -20) & (mv.MOONALT < -5) & (mv.TRANSPARENCY_GFA > 0)).to_numpy()
in_cut = dark & (night >= 20210604) & (night <= 20210612)
june_rest = dark & (ym == 202106) & ~in_cut
ref = dark & (ym != 202106) & (ym != 202202)
say(f"dark-time rows: 2021 June 4-12 N = {in_cut.sum()}; other June 2021 nights N = {june_rest.sum()}; "
    f"reference = all months except 2021 June and 2022 February N = {ref.sum():,}")
SMOOTH_PIX = 50; dw = float(np.median(np.diff(wl)))
med_ref = np.median(flux_v[ref], axis=0)
R = {}
for name, f in (("stored", flux_v), ("fixed", flux_fix)):
    for k, s in (("cut", in_cut), ("rest", june_rest)):
        R[name, k] = uniform_filter1d(np.median(f[s], axis=0) / np.clip(med_ref, 1e-6, None), size=SMOOTH_PIX)
        say(f"   {name:6s} {k:4s}: ratio of medians at 3700 / 4000 / 4500 / 5000 / 6000 / 8000 A: " +
            " / ".join(f"{R[name, k][np.argmin(np.abs(wl - w))]:.2f}" for w in (3700, 4000, 4500, 5000, 6000, 8000)) +
            f"; max {R[name, k].max():.2f}; median 3700-5000 A {np.median(R[name, k][(wl > 3700) & (wl < 5000)]):.2f}")
# the draft's figure (investigate_outlier_spectra.ipynb, "Figure B (JCAP version)"): every dark-time row of 2021 June against every other month
june_all = dark & (ym == 202106); ref_draft = dark & (ym != 202106)
say(f"selection of the draft's figure: all dark-time rows of 2021 June N = {june_all.sum()} against all other months N = {ref_draft.sum():,} "
    f"(2022 February included); June 4-12 holds {in_cut.sum()} of the {june_all.sum()}")
for name, f in (("stored", flux_v), ("fixed", flux_fix)):
    r = uniform_filter1d(np.median(f[june_all], axis=0) / np.clip(np.median(f[ref_draft], axis=0), 1e-6, None), size=SMOOTH_PIX)
    say(f"   {name:6s} all June: ratio of medians at 3700 / 4000 / 4500 / 5000 / 6000 / 8000 A: " +
        " / ".join(f"{r[np.argmin(np.abs(wl - w))]:.2f}" for w in (3700, 4000, 4500, 5000, 6000, 8000)) +
        f"; max {r.max():.2f}; median 3700-5000 A {np.median(r[(wl > 3700) & (wl < 5000)]):.2f}")
g_cat = cat[:, 0]
say(f"catalogued dark-time g: 2021 June 4-12 median {np.median(g_cat[in_cut]):.2f} (range {g_cat[in_cut].min():.2f}-{g_cat[in_cut].max():.2f}); "
    f"reference median {np.median(g_cat[ref]):.2f} (1-99% {np.percentile(g_cat[ref], 1):.2f}-{np.percentile(g_cat[ref], 99):.2f})")
say(f"g measured on the stored spectra of the June 4-12 dark-time rows: median {np.median(syn[in_cut, 0]):.2f} "
    f"(range {syn[in_cut, 0].min():.2f}-{syn[in_cut, 0].max():.2f})")
# which exposures do the stored spectra of the June 4-12 dark rows really belong to?
inv = np.empty_like(src); inv[src] = np.arange(len(src))      # inv[j] = METADATA row that owns FLUX row j
own = mv.iloc[inv[np.flatnonzero(in_cut)]]
say(f"the spectra stored in those {in_cut.sum()} rows belong to exposures with Moon altitude > 5 deg: {int((own.MOONALT > 5).sum())}, "
    f"Sun altitude > -20 deg: {int((own.SUNALT > -20).sum())}, dark-time: "
    f"{int(((own.SUNALT < -20) & (own.MOONALT < -5)).sum())}; their nights span {int(own.NIGHT.min())}-{int(own.NIGHT.max())}")
open(f"{TABLES}/dr1_vac_alignment.txt", "w").write("\n".join(out) + "\n")

# ---- figure: (a) stored spectrum vs catalogue photometry; (b) June 4-12 ratio before and after re-pairing ----
fig, (a0, a1) = plt.subplots(1, 2, figsize=(FIG_W, 0.46 * FIG_W), gridspec_kw=dict(width_ratios=[1, 1.4], wspace=0.34))
ok = ~np.isin(ym, BAD_MONTHS)
a0.scatter(cat[ok, 0], syn[ok, 0], s=2, color=C_UNASSIGNED, lw=0, rasterized=True, label=f"all other months ({ok.sum():,})", zorder=2)
for month, c, mk, lab in ((202202, "#4D4D4D", "s", "2022 February"), (202106, C_MEAS, "o", "2021 June")):
    s = ym == month
    a0.scatter(cat[s, 0], syn[s, 0], s=3.5, color=c, marker=mk, lw=0, alpha=0.7, rasterized=True, label=f"{lab} ({s.sum()})", zorder=3)
lim = [min(cat[:, 0].min(), syn[:, 0].min()) - 0.2, max(cat[:, 0].max(), syn[:, 0].max()) + 0.2]
a0.plot(lim, lim, color=C_GUIDE, lw=0.8, ls=GUIDE_LS, zorder=1)
a0.set_xlim(lim[::-1]); a0.set_ylim(lim[::-1]); a0.set_aspect("equal")
a0.set_xlabel(f"$g$ in the row's metadata ({MAG_UNIT})", fontsize=7); a0.set_ylabel(f"$g$ of the row's stored spectrum\n({MAG_UNIT})", fontsize=7)
a0.legend(loc="upper center", bbox_to_anchor=(0.5, 1.33), fontsize=6.5, handletextpad=0.1, markerscale=2, borderpad=0.2, labelspacing=0.25); minor(a0)
panel_label(a0, "(a)", x=0.04, y=0.97, fontsize=8.5)
a1.axhline(1, color=C_GUIDE, lw=0.8, ls=GUIDE_LS, zorder=1)
a1.plot(wl, R["stored", "cut"], color="#8A8A8A", lw=0.9, ls=DASH, label=f"rows as stored in the file ($N$ = {in_cut.sum()})")
a1.plot(wl, R["fixed", "cut"], color=C_MEAS, lw=1.0, label=f"spectra re-paired with their exposures ($N$ = {in_cut.sum()})")
a1.set_yscale("log"); a1.set_ylim(0.4, 40); a1.set_yticks([0.5, 1, 2, 5, 10]); a1.set_yticklabels(["0.5", "1", "2", "5", "10"])
a1.set_xlim(wl.min(), wl.max()); a1.set_xlabel("Wavelength (Å)")
a1.set_ylabel("Median dark-time spectrum, 2021 June 4–12\n/ all other months", fontsize=7)
a1.legend(loc="upper right", fontsize=6.5, labelspacing=0.3); a1.xaxis.set_minor_locator(AutoMinorLocator())
panel_label(a1, "(b)", x=0.02, y=0.97, fontsize=8.5)
save_fig(fig, "figA1_check_dr1_vac_june2021"); plt.close(fig)
print("DONE s0b_dr1_alignment")
