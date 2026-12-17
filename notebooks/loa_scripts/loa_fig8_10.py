# Figures 8-10: VAE reconstruction (held-out dark example), latent corner plot and UMAP, all on
# the VAE's own 10% held-out set (val_expids stored in laced-dew-35.eqx), split by sky regime.
import sys; sys.path.insert(0, '/tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad')
from loa_common import *
from scipy.stats import gaussian_kde
import umap

hdr = header(VAE_LOA)["training"]
print("checkpoint:", {k: hdr[k] for k in ("date", "epoch", "seed", "val_split", "test_recon", "test_loss")})
val_expids = np.asarray(hdr["val_expids"])
perm = np.random.default_rng(hdr["seed"]).permutation(len(meta_train)); n_test = int(hdr["val_split"] * len(meta_train))
assert set(meta_train.EXPID.iloc[perm[len(meta_train) - n_test:]]) == set(val_expids), "val_expids != last 10% of the seed-42 permutation"
test_rows = np.flatnonzero(meta_train.EXPID.isin(val_expids).to_numpy())
meta_test = meta_train.iloc[test_rows].reset_index(drop=True)
X_test = np.asarray(flux_train[test_rows], dtype=np.float32)
pd.DataFrame({"EXPID": meta_test.EXPID}).to_csv(f"vae_val_expids{SFX}.csv", index=False)

vae, _ = load_model("vae", path=VAE_LOA); vae = eqx.nn.inference_mode(vae)
def vae_mse(model, spectra, batch=512):
    out = []
    for s in range(0, len(spectra), batch):
        x = np.asarray(spectra[s:s + batch], dtype=np.float32)
        mean, _ = model.encode(jnp.asarray(x))
        out.append(((x - np.asarray(model.decode(mean))) ** 2).mean(axis=1))
    return np.concatenate(out)
def latent_mean(model, spectra, batch=512):
    out = []
    for s in range(0, len(spectra), batch):
        mean, _ = model.encode(jnp.asarray(np.asarray(spectra[s:s + batch], dtype=np.float32)))
        out.append(np.asarray(mean))
    return np.concatenate(out)

mse_test = vae_mse(vae, X_test)
REGIME_MASKS = {k: VARIANT_FILTERS[k](meta_test) for k in ("dark", "moon", "twilight")}
REGIME_MASKS["all"] = pd.Series(True, index=meta_test.index)
rows = []
for kind, mk in REGIME_MASKS.items():
    v = mse_test[mk.to_numpy()]; p16, p50, p84 = np.percentile(v, [16, 50, 84])
    rows.append(dict(regime=kind, n=len(v), p16=p16, median=p50, p84=p84, mean=v.mean()))
table = pd.DataFrame(rows)
print(f"\nheld-out set: {len(meta_test)} of {len(meta_train)} spectra, nights {meta_test.NIGHT.min()}-{meta_test.NIGHT.max()}\n")
print(table.round(4).to_string(index=False))
print("LaTeX (dark, moon, twilight): " + ", ".join(
    rf"${r.median:.3f}^{{+{r.p84 - r.median:.3f}}}_{{-{r.median - r.p16:.3f}}}$" for r in table.itertuples() if r.regime != "all"))

# ---- Figure 8: median-MSE dark held-out example ----
dark_test = np.flatnonzero(REGIME_MASKS["dark"].to_numpy())
med = np.median(mse_test[dark_test])
i = dark_test[np.argmin(np.abs(mse_test[dark_test] - med))]
x = X_test[i]; mean_i, _ = vae.encode(jnp.asarray(x[None])); r = np.asarray(vae.decode(mean_i))[0]; resid = x - r
print(f"\nExample: held-out row {i}, EXPID {meta_test.EXPID.iloc[i]}, NIGHT {meta_test.NIGHT.iloc[i]}, OBSALT {meta_test.OBSALT.iloc[i]:.1f}")
print(f"MSE {mse_test[i]:.4f} (dark held-out median {med:.4f}, 10/90th pct {np.percentile(mse_test[dark_test], 10):.4f}/{np.percentile(mse_test[dark_test], 90):.4f})")
print(f"Median |residual|/flux: {np.median(np.abs(resid) / np.abs(x)):.3f}")

ZOOMS = [(4750, 5000), (8600, 8750)]; ZOOM_C = ["#4393c3", "#d6604d"]; TINT, BAND = 0.07, 0.16
fig = plt.figure(figsize=(FIG_W, 0.95 * FIG_W))
gs = fig.add_gridspec(3, 2, height_ratios=[2.2, 1.5, 1.0], hspace=0.25, wspace=0.28)
ax0 = fig.add_subplot(gs[0, :]); axz = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]; ax3 = fig.add_subplot(gs[2, :], sharex=ax0)
ax0.plot(wl, x, color=C_OBS, lw=0.5, label="DESI sky spectrum")
ax0.plot(wl, r, color=C_RECON, lw=0.5, ls=DASH, label="VAE reconstruction (8-D latent)")
ax0.set_yscale("log"); ax0.set_ylim(0.1, 400); ax0.set_ylabel(FLUX_UNIT)
for (lo, hi), c in zip(ZOOMS, ZOOM_C): ax0.axvspan(lo, hi, color=c, alpha=BAND, lw=0)
ax0.legend(loc="upper left", frameon=True, fancybox=False, framealpha=0.95, edgecolor="0.6", handlelength=2.4, borderpad=0.5)
plt.setp(ax0.get_xticklabels(), visible=False)
for ax, (lo, hi), c in zip(axz, ZOOMS, ZOOM_C):
    m = (wl >= lo) & (wl <= hi)
    ax.set_facecolor((*plt.matplotlib.colors.to_rgb(c), TINT))
    ax.plot(wl[m], x[m], color=C_OBS, lw=0.8); ax.plot(wl[m], r[m], color=C_RECON, lw=0.8, ls=DASH)
    ax.set_xlim(lo, hi); ax.set_title(f"{lo}–{hi} Å", pad=3); ax.set_xlabel("Wavelength (Å)")
    ax.xaxis.set_minor_locator(AutoMinorLocator()); ax.yaxis.set_minor_locator(AutoMinorLocator())
axz[0].set_ylabel("Flux")
ax3.axhline(0, color="0.5", lw=0.5); ax3.plot(wl, resid, color=C_RESID, lw=0.4)
lim = 1.05 * np.percentile(np.abs(resid), 99.9); ax3.set_ylim(-lim, lim); ax3.set_xlim(3550, 9900)
ax3.set_xlabel("Wavelength (Å)"); ax3.set_ylabel("Obs. − recon.")
ax3.text(0.99, 0.92, f"MSE = {mse_test[i]:.4f}", ha="right", va="top", transform=ax3.transAxes, fontsize=7.5, color="0.3")
for ax, lab in zip([ax0, axz[0], axz[1], ax3], "abcd"):
    ax.text(-0.01, 1.02, f"({lab})", transform=ax.transAxes, ha="right", va="bottom", fontsize=9, fontweight="bold")
ax0.xaxis.set_minor_locator(AutoMinorLocator()); ax3.xaxis.set_minor_locator(AutoMinorLocator()); ax3.yaxis.set_minor_locator(AutoMinorLocator())
save_fig(fig, f"fig_vae_reconstruction{SFX}"); plt.close(fig)

# ---- Figures 9-10: latent structure of the held-out set by regime ----
COND_NAMES = ["Dark", "Moon", "Twilight"]
COND_C = {"Dark": REGIME_COLORS["dark"], "Moon": REGIME_COLORS["moon"], "Twilight": REGIME_COLORS["twilight"]}
Z = {k: latent_mean(vae, X_test[REGIME_MASKS[k.lower()].to_numpy()]) for k in COND_NAMES}
for k, v in Z.items(): print(f"{k:9s} {len(v):5d} held-out exposures  latent std per dim: {np.round(v.std(0), 2)}")
np.savez(f"{SCRATCH}/latent_loa.npz", **{k: v for k, v in Z.items()})
D = Z["Dark"].shape[1]

def density_contours(ax, x, y, color, levels=(0.393, 0.865), grid=60, lw=0.8):
    m = np.isfinite(x) & np.isfinite(y); x, y = x[m], y[m]
    kde = gaussian_kde(np.vstack([x, y]))
    xs = np.linspace(x.min(), x.max(), grid); ys = np.linspace(y.min(), y.max(), grid)
    X, Y = np.meshgrid(xs, ys); P = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    p_sorted = np.sort(P.ravel())[::-1]; cdf = np.cumsum(p_sorted); cdf /= cdf[-1]
    thresholds = sorted(p_sorted[np.searchsorted(cdf, lv)] for lv in levels)
    ax.contour(X, Y, P, levels=thresholds, colors=[color], linewidths=[lw * 0.7, lw], zorder=3)
    ax.contourf(X, Y, P, levels=[thresholds[-1], P.max()], colors=[color], alpha=0.12, zorder=2)

lim = [np.percentile(np.concatenate([Z[k][:, i] for k in COND_NAMES]), [0.5, 99.5]) for i in range(D)]
lim = [(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo)) for lo, hi in lim]
fig, axes = plt.subplots(D, D, figsize=(FIG_W, FIG_W)); fig.subplots_adjust(hspace=0.06, wspace=0.06)
for i in range(D):
    for j in range(D):
        ax = axes[i, j]
        if j > i: ax.set_visible(False); continue
        ax.tick_params(labelsize=6, length=2, pad=1.5)
        if i == j:
            bins = np.linspace(*lim[i], 40)
            for k in COND_NAMES: ax.hist(Z[k][:, i], bins=bins, density=True, histtype="step", color=COND_C[k], lw=0.8)
            ax.set_xlim(lim[i]); ax.set_yticks([]); ax.tick_params(left=False, right=False, top=False)
            for s in ("left", "right", "top"): ax.spines[s].set_visible(False)
        else:
            for k in COND_NAMES: density_contours(ax, Z[k][:, j], Z[k][:, i], COND_C[k])
            ax.set_xlim(lim[j]); ax.set_ylim(lim[i])
        ax.locator_params(nbins=3)
        if i < D - 1: ax.set_xticklabels([])
        if j > 0 or i == 0: ax.set_yticklabels([])
        if i == D - 1: ax.set_xlabel(f"$z_{{{j + 1}}}$", labelpad=1)
        if j == 0 and i > 0: ax.set_ylabel(f"$z_{{{i + 1}}}$", labelpad=1)
handles = [Line2D([], [], color=COND_C[k], lw=1.2, label=f"{k} ") for k in COND_NAMES]
fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.9, 0.88), frameon=True, title="Sky condition",
           title_fontsize=9, fontsize=9, handlelength=1.6)
save_fig(fig, f"fig_vae_latent_corner{SFX}"); plt.close(fig)

Z_all = np.concatenate([Z[k] for k in COND_NAMES]); cond_all = np.concatenate([[k] * len(Z[k]) for k in COND_NAMES])
SEED_UMAP = 42
emb = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=SEED_UMAP).fit_transform(Z_all)
order = np.random.default_rng(SEED_UMAP).permutation(len(emb))
fig, ax = plt.subplots(figsize=(FIG_W, 0.8 * FIG_W))
for k in COND_NAMES:
    m = cond_all[order] == k
    ax.scatter(emb[order][m, 0], emb[order][m, 1], s=4, color=COND_C[k], alpha=0.6, lw=0, rasterized=True, label=k)
ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2"); ax.set_xticks([]); ax.set_yticks([]); ax.tick_params(top=False, right=False)
leg = ax.legend(loc="lower right", frameon=True, markerscale=3, handletextpad=0.3, title="Sky condition")
for h in leg.legend_handles: h.set_alpha(1)
save_fig(fig, f"fig_vae_latent_umap{SFX}"); plt.close(fig)
print("DONE fig8-10")
