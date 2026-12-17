# Moonlit broadband application: Fig. 9 (MLP validation, four bands), Fig. 10 (KS91 + dark floor vs
# MLP on a fixed lunar geometry) and the paired comparison of both models against the measured V of
# the same MLP validation exposures (tables/ks91_mlp_paired.{csv,tex}).
from rev_common import *
import math, astropy.units as u
import speclite.filters
from specsim.atmosphere import krisciunas_schaefer
out = []
def say(s=""):
    print(s, flush=True); out.append(s)

mm, tr_idx, va_idx = bb_split()
model, _ = load_model("broadband", path=BB_LOA)
hdr = header(BB_LOA)["training"]
X_all = mm[BB_FEATURES].to_numpy(np.float32); Y_all = mm[BANDS].to_numpy(float)
P_all = np.asarray(jax.vmap(model)(jnp.asarray(X_all)))
say(f"MLP checkpoint {BB_LOA}: epoch {hdr.get('epoch')}; {len(tr_idx):,} train / {len(va_idx):,} validation Moon exposures")

# ---- Fig. 9: measured vs predicted on the MLP validation set -------------------------------
obs, pred = Y_all[va_idx], P_all[va_idx]; d = pred - obs
rmse, bias = np.sqrt((d ** 2).mean(0)), d.mean(0)
d_tr = P_all[tr_idx] - Y_all[tr_idx]
say(f"{'band':>4} {'N':>6} {'bias':>8} {'RMSE':>7} {'RMSE train':>11} {'slope':>7} {'sd pred/sd obs':>15} {'bias faintest 10%':>18} {'bias brightest 10%':>19}")
for j, b in enumerate(BANDS):
    o, p = obs[:, j], pred[:, j]; lo, hi = np.percentile(o, [10, 90])
    say(f"{b:>4} {len(o):>6d} {bias[j]:>+8.3f} {rmse[j]:>7.3f} {np.sqrt((d_tr[:, j] ** 2).mean()):>11.3f} {np.polyfit(o, p, 1)[0]:>7.3f} "
        f"{p.std() / o.std():>15.3f} {d[o >= hi, j].mean():>+18.3f} {d[o <= lo, j].mean():>+19.3f}")
zo, zp = obs[:, 3], pred[:, 3]
say(f"z band: measured range {zo.min():.2f}-{zo.max():.2f}, predicted range {zp.min():.2f}-{zp.max():.2f}; "
    f"for measured z > 19.5 (N = {(zo > 19.5).sum()}): mean predicted - measured {d[zo > 19.5, 3].mean():+.3f} mag; "
    f"measured sd by band " + ", ".join(f"{b} {obs[:, j].std():.2f}" for j, b in enumerate(BANDS)) +
    "; fraction of measured variance explained (1 - RMSE^2/var) " + ", ".join(f"{b} {1 - rmse[j] ** 2 / obs[:, j].var():.2f}" for j, b in enumerate(BANDS)))

fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 0.96 * FIG_W))
for ax, band, lab in zip(axes.ravel(), BANDS, "abcd"):
    j = BANDS.index(band); o, p = obs[:, j], pred[:, j]
    lo, hi = np.nanmin(np.r_[o, p]) - 0.15, np.nanmax(np.r_[o, p]) + 0.15
    ax.plot([lo, hi], [lo, hi], color=C_GUIDE, lw=0.8, ls=GUIDE_LS, zorder=3)
    ax.scatter(o, p, s=3.5, color=C_MLP, alpha=0.35, lw=0, rasterized=True, zorder=2)
    ax.set_xlim(hi, lo); ax.set_ylim(hi, lo); ax.set_aspect("equal"); minor(ax)      # brighter to the upper right
    panel_label(ax, f"({lab}) {FEAT_LABEL[band]} band", x=0.04, y=0.96, fontsize=8.5)
    ax.text(0.96, 0.04, f"bias {bias[j]:+.3f} mag\nRMSE {rmse[j]:.3f} mag", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7, color="0.2", linespacing=1.3)
for ax in axes[1, :]: ax.set_xlabel(f"Measured sky brightness ({MAG_UNIT})")
for ax in axes[:, 0]: ax.set_ylabel(f"MLP prediction ({MAG_UNIT})")
handles = [Line2D([0], [0], marker="o", ls="none", ms=3.5, mfc=C_MLP, mec="none", alpha=0.8, label=f"broadband MLP, validation exposures ($N$ = {len(va_idx):,})"),
           Line2D([0], [0], color=C_GUIDE, lw=0.8, ls=GUIDE_LS, label="identity")]
fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.53, 0.995), handletextpad=0.4, columnspacing=2.0)
fig.subplots_adjust(hspace=0.16, wspace=0.2, top=0.945)
save_fig(fig, "fig09_mlp_validation"); plt.close(fig)

# ---- shared pieces of the KS91 + floor baseline -----------------------------------------------
VBAND_EXT = 0.162                                  # SpecSim's KPNO V-band extinction coefficient (mag / airmass)
def ks_airmass(zen_deg): return 1.0 / np.sqrt(1.0 - 0.96 * np.sin(np.radians(zen_deg)) ** 2)
def ks_phase(moonfrac): return np.arccos(np.clip(2.0 * np.asarray(moonfrac, float) - 1.0, -1, 1)) / np.pi   # 0 = full, 1 = new
nz = (VARIANT_FILTERS["dark"](meta_train) & (meta_train.OBSALT > 70)).to_numpy()
dark_median_spec = np.median(rows_to_flux(np.flatnonzero(nz)), axis=0)
bessell_V = speclite.filters.load_filter("bessell-V")
dark_V_zenith = float(bessell_V.get_ab_magnitude(dark_median_spec * 1e-17 * u.erg / (u.cm ** 2 * u.s * u.Angstrom), wl * u.Angstrom))
say(f"dark floor: median of {int(nz.sum()):,} Dark spectra with OBSALT > 70 deg through Bessell V (AB) -> V = {dark_V_zenith:.3f} mag arcsec^-2 "
    f"(same routine on that spectrum via compute_broadband_mags: {compute_broadband_mags(wl, dark_median_spec[None])[0, 0]:.3f})")
def baseline_V(obs_zen, moon_zen, sep, phase, floor_airmass_term=True):
    """Total V of the baseline: KS91 scattered moonlight + DESI-derived dark floor, added in flux."""
    moon = krisciunas_schaefer(obs_zen * u.deg, moon_zen * u.deg, sep * u.deg, phase, VBAND_EXT).value
    floor = dark_V_zenith + (VBAND_EXT * (ks_airmass(obs_zen) - 1.0) if floor_airmass_term else 0.0)
    return -2.5 * np.log10(10.0 ** (-0.4 * moon) + 10.0 ** (-0.4 * floor)), moon, floor
MOONSEP_MIN, MOONSEP_MAX = max(31.0, math.ceil(mm.MOONSEP.min())), 90.0
OBSALT_MIN, OBSALT_MAX = max(31.0, math.ceil(mm.OBSALT.min())), 90.0
say(f"Moon training sample: MOONSEP {mm.MOONSEP.min():.1f}-{mm.MOONSEP.max():.1f}, OBSALT {mm.OBSALT.min():.1f}-{mm.OBSALT.max():.1f}, "
    f"MOONALT {mm.MOONALT.min():.1f}-{mm.MOONALT.max():.1f}, MOONFRAC {mm.MOONFRAC.min():.2f}-{mm.MOONFRAC.max():.2f}, "
    f"TRANSPARENCY_GFA {mm.TRANSPARENCY_GFA.min():.2f}-{mm.TRANSPARENCY_GFA.max():.2f}; comparison domain MOONSEP [{MOONSEP_MIN:.0f}, {MOONSEP_MAX:.0f}], "
    f"OBSALT [{OBSALT_MIN:.0f}, {OBSALT_MAX:.0f}] deg")

# ---- paired comparison against measured V ----------------------------------------------------
v = mm.iloc[va_idx].reset_index(drop=True); pV = P_all[va_idx, 0]
ok_meta = np.isfinite(v[BB_FEATURES + ["V"]].to_numpy(float)).all(1)
no_ecl = (v.ECLIPSE_FRAC == 0).to_numpy()
in_dom = ((v.MOONSEP >= MOONSEP_MIN) & (v.MOONSEP <= MOONSEP_MAX) & (v.OBSALT >= OBSALT_MIN) & (v.OBSALT <= OBSALT_MAX)).to_numpy()
sel = ok_meta & no_ecl & in_dom
say(f"paired sample: {len(v):,} MLP validation exposures -> finite V and inputs {ok_meta.sum():,} -> non-eclipse {int((ok_meta & no_ecl).sum()):,} "
    f"-> inside the comparison domain {sel.sum():,}")
s = v[sel]; measV = s.V.to_numpy(float)
ksV, ks_moon, ks_floor = baseline_V(90.0 - s.OBSALT.to_numpy(float), 90.0 - s.MOONALT.to_numpy(float), s.MOONSEP.to_numpy(float), ks_phase(s.MOONFRAC))
ksV_nofloorX, _, _ = baseline_V(90.0 - s.OBSALT.to_numpy(float), 90.0 - s.MOONALT.to_numpy(float), s.MOONSEP.to_numpy(float), ks_phase(s.MOONFRAC), False)
D = {"KS91 + dark floor": ksV - measV, "Broadband MLP": pV[sel] - measV}
assert np.isfinite(ksV).all()
stat = lambda x: dict(N=len(x), bias=x.mean(), rmse=np.sqrt((x ** 2).mean()), median=np.median(x), sd=x.std(),
                      p16=np.percentile(x, 16), p84=np.percentile(x, 84), frac_within_0p2=np.mean(np.abs(x) < 0.2))
rows = [dict(model=k, subset="all paired", **stat(x)) for k, x in D.items()]
rows.append(dict(model="KS91 + dark floor (no airmass term on the floor)", subset="all paired", **stat(ksV_nofloorX - measV)))
rows.append(dict(model="KS91 moonlight only (no floor)", subset="all paired", **stat(ks_moon - measV)))
subsets = {"TRANSPARENCY_GFA >= 0.9": (s.TRANSPARENCY_GFA >= 0.9).to_numpy(), "TRANSPARENCY_GFA < 0.9": (s.TRANSPARENCY_GFA < 0.9).to_numpy()}
for name, col, edges in (("MOONSEP", "MOONSEP", [31, 50, 70, 90.001]), ("MOONFRAC", "MOONFRAC", [0.5, 0.7, 0.9, 1.001]), ("MOONALT", "MOONALT", [5, 25, 45, 90])):
    for a, b in zip(edges[:-1], edges[1:]):
        subsets[f"{name} [{a:g}, {b:.3g})"] = ((s[col] >= a) & (s[col] < b)).to_numpy()
for name, msk in subsets.items():
    rows += [dict(model=k, subset=name, **stat(x[msk])) for k, x in D.items()]
T = pd.DataFrame(rows); T.to_csv(f"{TABLES}/ks91_mlp_paired.csv", index=False)
say("paired comparison, dV = predicted total V - measured V (mag arcsec^-2):")
say("   " + T.round(3).to_string(index=False).replace("\n", "\n   "))
rng = np.random.default_rng(0); a, b = D["KS91 + dark floor"], D["Broadband MLP"]
boot = np.array([(lambda i: np.sqrt((a[i] ** 2).mean()) - np.sqrt((b[i] ** 2).mean()))(rng.integers(0, len(a), len(a))) for _ in range(4000)])
say(f"RMSE(KS91 + floor) - RMSE(MLP) = {np.sqrt((a ** 2).mean()) - np.sqrt((b ** 2).mean()):.3f} mag, bootstrap 95% interval "
    f"[{np.percentile(boot, 2.5):.3f}, {np.percentile(boot, 97.5):.3f}]; MLP has the smaller |dV| in {100 * np.mean(np.abs(b) < np.abs(a)):.1f}% of exposures; "
    f"MLP V RMSE on its full validation set {rmse[0]:.3f} (N = {len(va_idx):,}) vs paired subset {np.sqrt((b ** 2).mean()):.3f} (N = {len(b):,})")
say(f"baseline composition on the paired sample: floor share of the total V flux, median {np.median(10 ** (-0.4 * (ks_floor - ksV))):.2f} "
    f"(16-84% {np.percentile(10 ** (-0.4 * (ks_floor - ksV)), 16):.2f}-{np.percentile(10 ** (-0.4 * (ks_floor - ksV)), 84):.2f})")
pd.DataFrame({"EXPID": s.EXPID.to_numpy(), "V_measured": measV, "V_ks91_floor": ksV, "V_mlp": pV[sel], "MOONSEP": s.MOONSEP.to_numpy(),
              "OBSALT": s.OBSALT.to_numpy(), "MOONALT": s.MOONALT.to_numpy(), "MOONFRAC": s.MOONFRAC.to_numpy(),
              "TRANSPARENCY_GFA": s.TRANSPARENCY_GFA.to_numpy()}).to_csv(f"{CACHE}/ks91_mlp_paired_exposures.csv", index=False)
r0, r1 = T.iloc[0], T.iloc[1]
open(f"{TABLES}/ks91_mlp_paired.tex", "w").write(
    "% dV = predicted total V - measured V on the same exposures; generated by s4_mlp_ks91.py\n"
    "\\begin{table}\n\\centering\n\\begin{tabular}{lccc}\n\\hline\nModel & $N$ & Mean $\\Delta V$ & RMSE \\\\\n & & (mag arcsec$^{-2}$) & (mag arcsec$^{-2}$) \\\\\n\\hline\n"
    f"KS91 moonlight + dark floor & {int(r0.N):,} & ${r0.bias:+.3f}$ & {r0.rmse:.3f} \\\\\n".replace(",", "{,}")
    + f"Broadband MLP & {int(r1.N):,} & ${r1.bias:+.3f}$ & {r1.rmse:.3f} \\\\\n".replace(",", "{,}")
    + "\\hline\n\\end{tabular}\n\\caption{Total moonlit $V$ against DESI measurements for the same non-eclipse MLP validation exposures inside the comparison "
      "domain; $\\Delta V$ is predicted minus measured.}\n\\label{tab:ks91_mlp_paired}\n\\end{table}\n")

# supplementary diagnostic (not one of the 12 figures): residual distributions and their run with Moon separation
fig, (a0, a1) = plt.subplots(1, 2, figsize=(FIG_W, 0.4 * FIG_W), gridspec_kw=dict(wspace=0.25))
edges = np.linspace(-1.0, 1.0, 51)
a0.hist(np.clip(D["KS91 + dark floor"], -1, 1), bins=edges, color=C_SPECSIM, alpha=0.25, lw=0); a0.hist(np.clip(D["KS91 + dark floor"], -1, 1), bins=edges, histtype="step", color=C_SPECSIM, lw=1.0, ls=DASHDOT)
a0.hist(np.clip(D["Broadband MLP"], -1, 1), bins=edges, histtype="step", color=C_MLP, lw=1.1)
a0.axvline(0, color=C_GUIDE, lw=0.8, ls=GUIDE_LS); a0.set_xlabel(r"$\Delta V$ = predicted $-$ measured (" + MAG_UNIT + ")"); a0.set_ylabel("Exposures"); minor(a0)
a0.legend(handles=[Patch(fc=C_SPECSIM, alpha=0.35, ec=C_SPECSIM, label="KS91 + dark floor"), Line2D([0], [0], color=C_MLP, lw=1.1, label="broadband MLP")], loc="upper left", fontsize=6.5)
sep = s.MOONSEP.to_numpy(float); be = np.quantile(sep, np.linspace(0, 1, 9)); xc = 0.5 * (be[1:] + be[:-1])
for k, c, mk, ls in (("KS91 + dark floor", C_SPECSIM, "D", DASHDOT), ("Broadband MLP", C_MLP, "o", "-")):
    idx = np.clip(np.digitize(sep, be) - 1, 0, 7)
    med = np.array([np.median(D[k][idx == i]) for i in range(8)]); lo = np.array([np.percentile(D[k][idx == i], 16) for i in range(8)]); hi = np.array([np.percentile(D[k][idx == i], 84) for i in range(8)])
    a1.fill_between(xc, lo, hi, color=c, alpha=0.15, lw=0); a1.plot(xc, med, color=c, marker=mk, ms=3, lw=1.0, ls=ls, label=k)
a1.axhline(0, color=C_GUIDE, lw=0.8, ls=GUIDE_LS); a1.set_xlabel("Moon–target separation (deg)"); a1.set_ylabel(r"$\Delta V$ (" + MAG_UNIT + ")"); minor(a1)
save_fig(fig, "aux_ks91_mlp_paired_residuals"); plt.close(fig)

# ---- Fig. 10: fixed lunar geometry maps --------------------------------------------------------
moon_zenith_deg, moon_azimuth_deg, moon_phase_ks = 45.0, 0.0, 0.25
moon_alt_deg = 90.0 - moon_zenith_deg
moon_illum_frac = 0.5 * (1 + np.cos(np.pi * moon_phase_ks))
assert abs(ks_phase(moon_illum_frac) - moon_phase_ks) < 1e-9
transparency_gfa, eclipse_frac, ngrid = 0.95, 0.0, 250
obs_zenith_1d = np.linspace(0.0, 90.0, ngrid, endpoint=False); obs_az_1d = np.linspace(0.0, 360.0, ngrid)
obs_az_2d, obs_zenith_2d = np.meshgrid(obs_az_1d, obs_zenith_1d, indexing="ij"); obs_alt_2d = 90.0 - obs_zenith_2d
cos_sep = (np.cos(np.radians(moon_zenith_deg)) * np.cos(np.radians(obs_zenith_2d))
           + np.cos(np.radians(moon_azimuth_deg - obs_az_2d)) * np.sin(np.radians(moon_zenith_deg)) * np.sin(np.radians(obs_zenith_2d)))
sep_deg = np.degrees(np.arccos(np.clip(cos_sep, -1, 1)))
theta_2d, r_2d = np.radians(obs_az_2d), obs_zenith_2d
valid_mask = (sep_deg >= MOONSEP_MIN) & (sep_deg <= MOONSEP_MAX) & (obs_alt_2d >= OBSALT_MIN) & (obs_alt_2d <= OBSALT_MAX)
base_V, _, _ = baseline_V(obs_zenith_2d, moon_zenith_deg, sep_deg, moon_phase_ks)
grid_in = np.column_stack([sep_deg.ravel(), obs_alt_2d.ravel(), np.full(sep_deg.size, moon_alt_deg), np.full(sep_deg.size, moon_illum_frac),
                           np.full(sep_deg.size, transparency_gfa), np.full(sep_deg.size, eclipse_frac)]).astype(np.float32)
mlp_V = np.asarray(jax.vmap(model)(jnp.asarray(grid_in)))[:, 0].reshape(sep_deg.shape)
residual = mlp_V - base_V; res_valid = residual[valid_mask]
both = np.r_[base_V[valid_mask], mlp_V[valid_mask]]
vmin_v, vmax_v = math.floor(both.min() / 0.25) * 0.25, math.ceil(both.max() / 0.25) * 0.25
res_lim = math.ceil(np.percentile(np.abs(res_valid), 99) / 0.1) * 0.1
n_clip = int((np.abs(res_valid) > res_lim).sum())

def polar_map(ax, data, cmap, vmin, vmax, nlevels=50, mask=None):
    """Filled map of `data` where `mask` holds (everywhere it is finite if mask is None), with the comparison-domain boundary on top."""
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1); ax.set_ylim(0.0, 90.0)
    plot = data if mask is None else np.where(mask, data, np.nan)
    cs = ax.contourf(theta_2d, r_2d, plot, levels=np.linspace(vmin, vmax, nlevels + 1), cmap=cmap, vmin=vmin, vmax=vmax, extend="both")
    for c in cs.collections if hasattr(cs, "collections") else []: c.set_rasterized(True)
    ax.contour(theta_2d, r_2d, valid_mask.astype(float), levels=[0.5], colors="0.25", linewidths=0.5, linestyles=[DASH])
    ax.scatter(np.radians(moon_azimuth_deg), moon_zenith_deg, s=34, marker="o", color="w", edgecolor="k", lw=0.7, zorder=5)
    ax.set_thetagrids([0, 90, 180, 270], ["N", "E", "S", "W"])
    ax.set_rgrids([30, 60], ["30°", "60°"], fontsize=6, color="0.35"); ax.set_rlabel_position(22.5)
    ax.grid(color="0.75", lw=0.4); ax.spines["polar"].set_linewidth(0.6); ax.tick_params(pad=1)
    return cs

fig = plt.figure(figsize=(FIG_W, 0.37 * FIG_W))
gs = fig.add_gridspec(1, 9, width_ratios=[1, 0.36, 1, 0.22, 0.045, 0.62, 1, 0.22, 0.045], wspace=0.0, left=0.03, right=0.92, top=0.84, bottom=0.15)
ax0, ax1 = fig.add_subplot(gs[0, 0], projection="polar"), fig.add_subplot(gs[0, 2], projection="polar")
cax_v = fig.add_subplot(gs[0, 4]); ax2 = fig.add_subplot(gs[0, 6], projection="polar"); cax_dv = fig.add_subplot(gs[0, 8])
for cax in (cax_v, cax_dv):
    p = cax.get_position(); cax.set_position([p.x0, p.y0 + 0.11 * p.height, p.width, 0.78 * p.height])
# (a) the baseline wherever it is defined (whole sky above the horizon); (b) the MLP only inside its comparison domain; (c) common support
assert np.isfinite(base_V).all()
m0 = polar_map(ax0, base_V, "YlGnBu", vmin_v, vmax_v); m1 = polar_map(ax1, mlp_V, "YlGnBu", vmin_v, vmax_v, mask=valid_mask)
m2 = polar_map(ax2, residual, "RdBu", -res_lim, res_lim, mask=valid_mask)
cb_v = fig.colorbar(m1, cax=cax_v, ticks=np.arange(math.ceil(vmin_v / 0.5) * 0.5, vmax_v + 1e-6, 0.5)); cb_v.set_label(f"$V$ ({MAG_UNIT})", labelpad=2)
cb_v.ax.invert_yaxis()                                  # brighter sky at the top
cb_dv = fig.colorbar(m2, cax=cax_dv, ticks=np.round(np.linspace(-res_lim, res_lim, 5), 2)); cb_dv.set_label(r"$\Delta V$ (" + MAG_UNIT + ")", labelpad=2)
for cb in (cb_v, cb_dv): cb.ax.tick_params(labelsize=6.5, length=2); cb.outline.set_linewidth(0.6)
for ax, lab, title in zip((ax0, ax1, ax2), "abc", ("KS91 moonlight + dark floor", "Broadband MLP", "MLP $-$ (KS91 + floor)")):
    ax.set_title(f"({lab}) {title}", pad=9, fontsize=8)
fig.legend(handles=[Line2D([], [], color="0.25", lw=0.8, ls=DASH, label="MLP comparison domain"),
                    Line2D([], [], ls="none", marker="o", ms=5.5, mfc="w", mec="k", mew=0.7, label="Moon")],
           loc="lower center", bbox_to_anchor=(0.475, -0.005), ncol=2, columnspacing=2.5, handlelength=2.6, fontsize=7.2)
save_fig(fig, "fig10_ks91_mlp_maps"); plt.close(fig)
say(f"Fig. 10: Moon at zenith angle {moon_zenith_deg:.0f} deg, azimuth {moon_azimuth_deg:.0f} deg, KS phase {moon_phase_ks} (illuminated fraction "
    f"{100 * moon_illum_frac:.0f}%), TRANSPARENCY_GFA {transparency_gfa}, ECLIPSE_FRAC 0; (a) KS91 + floor over the whole sky above the horizon, (b) MLP and (c) difference only inside the comparison domain "
    f"(MOONSEP [{MOONSEP_MIN:.0f}, {MOONSEP_MAX:.0f}] deg, OBSALT [{OBSALT_MIN:.0f}, {OBSALT_MAX:.0f}] deg; {100 * valid_mask.mean():.0f}% of grid points); "
    f"common V scale {vmin_v:.2f}-{vmax_v:.2f}; baseline V range {base_V[valid_mask].min():.2f}-{base_V[valid_mask].max():.2f}, MLP V range "
    f"{mlp_V[valid_mask].min():.2f}-{mlp_V[valid_mask].max():.2f}")
say(f"   dV = MLP - (KS91 + floor) inside the domain: median {np.median(res_valid):+.3f}, 16-84% [{np.percentile(res_valid, 16):+.3f}, {np.percentile(res_valid, 84):+.3f}], "
    f"range [{res_valid.min():+.3f}, {res_valid.max():+.3f}]; colour scale clipped at +/-{res_lim:.1f} ({100 * n_clip / res_valid.size:.1f}% of grid points beyond); "
    f"negative dV = MLP predicts a brighter sky")
outside = ~valid_mask; near = sep_deg < MOONSEP_MIN; low = obs_alt_2d < OBSALT_MIN
say(f"   panel (a), full KS91 + floor grid: V range {base_V.min():.2f}-{base_V.max():.2f}; on the common colour scale {100 * np.mean(base_V < vmin_v):.1f}% of grid points are "
    f"brighter than {vmin_v:.2f} (colour-bar extension; {100 * np.mean((base_V < vmin_v) & near) / max(np.mean(base_V < vmin_v), 1e-12):.0f}% of them within {MOONSEP_MIN:.0f} deg of the Moon, "
    f"the rest below {obs_alt_2d[(base_V < vmin_v) & ~near].max() if ((base_V < vmin_v) & ~near).any() else float('nan'):.0f} deg altitude) and "
    f"{100 * np.mean(base_V > vmax_v):.1f}% fainter than {vmax_v:.2f}; outside the comparison domain: separation < {MOONSEP_MIN:.0f} deg {100 * near.mean():.0f}% of grid points "
    f"(V {base_V[near].min():.2f}-{base_V[near].max():.2f}), altitude < {OBSALT_MIN:.0f} deg {100 * low.mean():.0f}% (V {base_V[low].min():.2f}-{base_V[low].max():.2f}), "
    f"separation > {MOONSEP_MAX:.0f} deg {100 * np.mean(sep_deg > MOONSEP_MAX):.0f}%. Grid is uniform in azimuth and zenith angle, not in solid angle. "
    f"SpecSim's krisciunas_schaefer applies KS91 eq. 21 at every separation (KS91 give a separate form below 10 deg).")
open(f"{TABLES}/mlp_ks91_summary.txt", "w").write("\n".join(out) + "\n")
print("DONE s4_mlp_ks91")
