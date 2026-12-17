# Figure 19: specsim (KS91 + dark floor) vs desisky broadband predictor, V band on the sky.
# Loa version: broadband_moon.eqx and a dark floor from the Loa training set (dark, OBSALT > 70).
import sys; sys.path.insert(0, '/tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad')
from loa_common import *
BB_LOA = "broadband_moon_v2.eqx"
import math, astropy.units as u
import speclite.filters
from specsim.atmosphere import krisciunas_schaefer

moon_zenith_deg, moon_azimuth_deg, moon_phase_ks = 45.0, 0.0, 0.25
moon_alt_deg = 90.0 - moon_zenith_deg
moon_illum_frac = 0.5 * (1 + np.cos(np.pi * moon_phase_ks))
transparency_gfa, eclipse_frac = 0.95, 0.0
ngrid = 250
obs_zenith_1d = np.linspace(0.0, 90.0, ngrid, endpoint=False); obs_az_1d = np.linspace(0.0, 360.0, ngrid)
obs_az_2d, obs_zenith_2d = np.meshgrid(obs_az_1d, obs_zenith_1d, indexing='ij')
obs_alt_2d = 90.0 - obs_zenith_2d
cos_sep = (np.cos(np.radians(moon_zenith_deg)) * np.cos(np.radians(obs_zenith_2d))
           + np.cos(np.radians(moon_azimuth_deg - obs_az_2d)) * np.sin(np.radians(moon_zenith_deg)) * np.sin(np.radians(obs_zenith_2d)))
sep_deg = np.degrees(np.arccos(np.clip(cos_sep, -1, 1)))
theta_2d = np.radians(obs_az_2d); r_2d = obs_zenith_2d

# Training envelope of the broadband model (moon regime).
mm = pd.read_csv(MOON_META)
print(f"moon training sample: MOONSEP {mm.MOONSEP.min():.1f}-{mm.MOONSEP.max():.1f}, OBSALT {mm.OBSALT.min():.1f}-{mm.OBSALT.max():.1f}, "
      f"MOONALT {mm.MOONALT.min():.1f}-{mm.MOONALT.max():.1f}, MOONFRAC {mm.MOONFRAC.min():.2f}-{mm.MOONFRAC.max():.2f}")
MOONSEP_MIN, MOONSEP_MAX = max(31.0, math.ceil(mm.MOONSEP.min())), 90.0
OBSALT_MIN, OBSALT_MAX = max(31.0, math.ceil(mm.OBSALT.min())), 90.0
valid_mask = ((sep_deg >= MOONSEP_MIN) & (sep_deg <= MOONSEP_MAX) & (obs_alt_2d >= OBSALT_MIN) & (obs_alt_2d <= OBSALT_MAX))

# Dark floor: median near-zenith dark spectrum from the training set, through Bessell V.
nz = (VARIANT_FILTERS["dark"](meta_train) & (meta_train.OBSALT > 70)).to_numpy()
dark_median_spec = np.median(rows_to_flux(np.flatnonzero(nz)), axis=0)
dark_V_zenith = speclite.filters.load_filter('bessell-V').get_ab_magnitude(
    dark_median_spec * 1e-17 * u.erg / (u.cm**2 * u.s * u.Angstrom), wl * u.Angstrom)
print(f"dark floor: {int(nz.sum())} dark spectra with OBSALT > 70 deg -> V = {dark_V_zenith:.3f} mag/arcsec^2")
vband_extinction = 0.162
ks_moon_V = krisciunas_schaefer(obs_zenith_2d * u.deg, moon_zenith_deg * u.deg, sep_deg * u.deg, moon_phase_ks, vband_extinction).value
airmass_2d = 1.0 / np.sqrt(1.0 - 0.96 * np.sin(np.radians(obs_zenith_2d))**2)
dark_V_pointing = dark_V_zenith + vband_extinction * (airmass_2d - 1.0)
specsim_total_V = -2.5 * np.log10(10.0 ** (-0.4 * ks_moon_V) + 10.0 ** (-0.4 * dark_V_pointing))

model, _ = load_model("broadband", path=BB_LOA)
n_points = obs_zenith_2d.size
inputs = np.column_stack([sep_deg.ravel(), obs_alt_2d.ravel(), np.full(n_points, moon_alt_deg), np.full(n_points, moon_illum_frac),
                          np.full(n_points, transparency_gfa), np.full(n_points, eclipse_frac)]).astype(np.float32)
preds_np = np.array(jax.vmap(model)(jnp.array(inputs)))
desisky_V = preds_np[:, 0].reshape(obs_zenith_2d.shape)
moon_az_rad = np.radians(moon_azimuth_deg)
def _round_vrange(vmin, vmax, step=0.05):
    return math.floor(vmin / step) * step, math.ceil(vmax / step) * step

FIG_W19 = 6.3
residual = desisky_V - specsim_total_V
spec_full_finite = specsim_total_V[np.isfinite(specsim_total_V)]
vmin_v, vmax_v = _round_vrange(np.percentile(spec_full_finite, 1), np.percentile(spec_full_finite, 99), step=0.25)
v_ticks = np.arange(math.ceil(vmin_v / 0.5) * 0.5, vmax_v + 1e-6, 0.5)
res_valid = residual[valid_mask]
res_abs_max = math.ceil(np.nanpercentile(np.abs(res_valid), 99) / 0.1) * 0.1
dv_ticks = np.round(np.linspace(-res_abs_max, res_abs_max, 5), 2)

def paper_polar_ax(ax, data, cmap, vmin, vmax, mask=None, nlevels=50):
    ax.set_theta_zero_location('N'); ax.set_theta_direction(-1); ax.set_ylim(0., 90.)
    plot_data = data.astype(float).copy()
    if mask is not None: plot_data[~mask] = np.nan
    cax = ax.contourf(theta_2d, r_2d, plot_data, levels=np.linspace(vmin, vmax, nlevels + 1), cmap=cmap, vmin=vmin, vmax=vmax, extend='both')
    ax.scatter(moon_az_rad, moon_zenith_deg, s=40, marker='o', color='w', edgecolor='k', lw=0.7, zorder=5)
    ax.set_thetagrids([0, 90, 180, 270], ['N', 'E', 'S', 'W'])
    ax.set_rgrids([30, 60], ['30°', '60°'], fontsize=6.5, color='0.35'); ax.set_rlabel_position(22.5)
    ax.grid(color='0.75', lw=0.5); ax.spines['polar'].set_linewidth(0.6); ax.tick_params(pad=1)
    return cax

fig = plt.figure(figsize=(FIG_W19, 0.40 * FIG_W19))
gs = fig.add_gridspec(1, 9, width_ratios=[1, 0.36, 1, 0.22, 0.045, 0.62, 1, 0.22, 0.045], wspace=0.0, left=0.03, right=0.92, top=0.86, bottom=0.06)
ax0 = fig.add_subplot(gs[0, 0], projection='polar'); ax1 = fig.add_subplot(gs[0, 2], projection='polar')
cax_v = fig.add_subplot(gs[0, 4]); ax2 = fig.add_subplot(gs[0, 6], projection='polar'); cax_dv = fig.add_subplot(gs[0, 8])
for cax in (cax_v, cax_dv):
    p = cax.get_position(); cax.set_position([p.x0, p.y0 + 0.11 * p.height, p.width, 0.78 * p.height])
m0 = paper_polar_ax(ax0, specsim_total_V, 'YlGnBu', vmin_v, vmax_v)
ax0.contour(theta_2d, r_2d, valid_mask.astype(float), levels=[0.5], colors='k', linewidths=0.7, linestyles='--')
m1 = paper_polar_ax(ax1, desisky_V, 'YlGnBu', vmin_v, vmax_v, mask=valid_mask)
m2 = paper_polar_ax(ax2, residual, 'RdBu', -res_abs_max, res_abs_max, mask=valid_mask)
cb_v = fig.colorbar(m1, cax=cax_v, ticks=v_ticks); cb_v.set_label(r'$V$ (mag arcsec$^{-2}$)', labelpad=2)
cb_dv = fig.colorbar(m2, cax=cax_dv, ticks=dv_ticks); cb_dv.set_label(r'$\Delta V$ (mag arcsec$^{-2}$)', labelpad=2)
for cb in (cb_v, cb_dv): cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_linewidth(0.6)
for ax, lab, title in zip((ax0, ax1, ax2), 'abc', ('specsim (KS91 + dark floor)', 'desisky', r'desisky $-$ specsim')):
    ax.set_title(f'({lab}) {title}', pad=10)
save_fig(fig, f"fig_specsim_vband_residual_v2{SFX}"); plt.close(fig)

print("Caption: moon zenith = %.0f deg, azimuth = %.0f deg, illumination = %.0f%%, transparency = %.2f; desisky shown for "
      "MOONSEP in [%.0f, %.0f] deg and OBSALT in [%.0f, %.0f] deg." % (moon_zenith_deg, moon_azimuth_deg, 100 * moon_illum_frac,
      transparency_gfa, MOONSEP_MIN, MOONSEP_MAX, OBSALT_MIN, OBSALT_MAX))
print(f"V residual (desisky - specsim) in valid region: median {np.median(res_valid):+.3f}, 16-84% [{np.percentile(res_valid, 16):+.3f}, "
      f"{np.percentile(res_valid, 84):+.3f}], range [{res_valid.min():+.3f}, {res_valid.max():+.3f}], |res|>0.2: {100 * np.mean(np.abs(res_valid) > 0.2):.1f}%")
print("DONE fig19")
