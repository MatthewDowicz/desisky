# Figure 7: broadband predictor, predicted vs observed on its held-out 30% validation set.
# broadband_moon.eqx stores the validation EXPIDs, so no split replay is needed.
import sys; sys.path.insert(0, '/tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad')
from loa_common import *
BB_LOA = "broadband_moon_v2.eqx"

BB_FEATURES = ["MOONSEP", "OBSALT", "MOONALT", "MOONFRAC", "TRANSPARENCY_GFA", "ECLIPSE_FRAC"]
hdr = header(BB_LOA)
print("checkpoint:", {k: hdr["training"][k] for k in ("date", "epoch", "test_loss", "train_loss")}, hdr["training"]["config"])
meta_bb_all = pd.read_csv(MOON_META)
if "val_expids" in hdr["training"]:
    val_expids = np.asarray(hdr["training"]["val_expids"])
else:
    # Local train_broadband.py run: replay its torch.random_split (seed 42, 30%) on the same rows.
    import torch
    from torch.utils.data import random_split
    n = len(meta_bb_all); n_test = int(0.3 * n)
    _, test_set = random_split(range(n), [n - n_test, n_test], generator=torch.Generator().manual_seed(42))
    val_expids = meta_bb_all.EXPID.to_numpy()[np.sort(np.asarray(test_set.indices))]
    frozen = pd.read_csv(f"broadband_val_expids{SFX}.csv").EXPID.to_numpy()
    assert set(frozen) == set(val_expids), "replayed torch split differs from the first Loa checkpoint's val_expids"
    print("replayed torch split matches the frozen validation EXPIDs of broadband_moon.eqx")
assert set(meta_bb_all.EXPID) == set(meta_train[VARIANT_FILTERS["moon"](meta_train)].EXPID)
assert np.isin(val_expids, meta_bb_all.EXPID).all()
val = meta_bb_all.EXPID.isin(val_expids).to_numpy()
train_idx, test_idx = np.flatnonzero(~val), np.flatnonzero(val)
print(f"{len(meta_bb_all)} moon exposures (TRANSPARENCY_GFA min {meta_bb_all.TRANSPARENCY_GFA.min():.3f}): "
      f"{len(train_idx)} train / {len(test_idx)} held-out; ECLIPSE_FRAC>0 in {int((meta_bb_all.ECLIPSE_FRAC > 0).sum())} rows")
pd.DataFrame({"EXPID": val_expids}).to_csv(f"broadband_val_expids_v2{SFX}.csv", index=False)

bb_model, _ = load_model("broadband", path=BB_LOA)
X_all = meta_bb_all[BB_FEATURES].to_numpy(dtype=np.float32)
Y_all = meta_bb_all[BANDS].to_numpy(dtype=float)
P_all = np.asarray(jax.vmap(bb_model)(jnp.asarray(X_all)))
def rmse_bias(idx):
    d = P_all[idx] - Y_all[idx]
    return np.sqrt(np.mean(d ** 2, axis=0)), np.mean(d, axis=0)
rmse_train, bias_train = rmse_bias(train_idx)
rmse, bias = rmse_bias(test_idx)
print(f"{'band':>4} {'RMSE train':>11} {'RMSE val':>10} {'bias val':>10}")
for j, b in enumerate(BANDS):
    print(f"{b:>4} {rmse_train[j]:>11.3f} {rmse[j]:>10.3f} {bias[j]:>+10.3f}")
print("header per_band_rmse:", {k: round(v, 3) for k, v in hdr["training"]["per_band_rmse"].items()})
mags_obs, mags_pred = Y_all[test_idx], P_all[test_idx]
meta_bb = meta_bb_all.iloc[test_idx]
print(f"Figure uses N = {len(meta_bb)} validation exposures, nights {meta_bb.NIGHT.min()}-{meta_bb.NIGHT.max()}")

fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 0.96 * FIG_W))
for ax, band, lab in zip(axes.ravel(), BANDS, "abcd"):
    j = BANDS.index(band); o, p = mags_obs[:, j], mags_pred[:, j]
    lo, hi = np.nanmin(np.r_[o, p]) - 0.15, np.nanmax(np.r_[o, p]) + 0.15
    ax.plot([lo, hi], [lo, hi], color="0.35", lw=0.7, ls=(0, (4, 2)), zorder=1)
    ax.scatter(o, p, s=4, color=C_PRED, alpha=0.35, lw=0, rasterized=True, zorder=2)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.xaxis.set_minor_locator(AutoMinorLocator()); ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.text(0.04, 0.96, f"{band} band", transform=ax.transAxes, ha="left", va="top", fontsize=9)
    ax.text(0.96, 0.04, f"RMSE = {rmse[j]:.3f} mag\nbias = {bias[j]:+.3f} mag", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, color="0.3", linespacing=1.3)
    ax.text(-0.01, 1.02, f"({lab})", transform=ax.transAxes, ha="right", va="bottom", fontsize=9, fontweight="bold")
for ax in axes[1, :]: ax.set_xlabel(r"Observed sky brightness (mag arcsec$^{-2}$)")
for ax in axes[:, 0]: ax.set_ylabel(r"Predicted (mag arcsec$^{-2}$)")
fig.subplots_adjust(hspace=0.2, wspace=0.25)
save_fig(fig, f"fig_broadband_pred_vs_obs_v2{SFX}"); plt.close(fig)
print("DONE fig7")
