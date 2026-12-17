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

# ---- Figures 9-10 on ALL exposures per regime (not only the held-out set) ----
COND_NAMES = ["Dark", "Moon", "Twilight"]
COND_C = {"Dark": REGIME_COLORS["dark"], "Moon": REGIME_COLORS["moon"], "Twilight": REGIME_COLORS["twilight"]}
Z = {k: latent_mean(vae, rows_to_flux(np.flatnonzero(VARIANT_FILTERS[k.lower()](meta_train).to_numpy()))) for k in COND_NAMES}
for k, v in Z.items(): print(f"{k:9s} {len(v):5d} exposures (all)  latent std per dim: {np.round(v.std(0), 2)}")
np.savez(f"{SCRATCH}/latent_all_loa.npz", **{k: v for k, v in Z.items()})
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
save_fig(fig, f"fig_vae_latent_corner_all{SFX}"); plt.close(fig)

Z_all = np.concatenate([Z[k] for k in COND_NAMES]); cond_all = np.concatenate([[k] * len(Z[k]) for k in COND_NAMES])
SEED_UMAP = 42
emb = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=SEED_UMAP).fit_transform(Z_all)
order = np.random.default_rng(SEED_UMAP).permutation(len(emb))
fig, ax = plt.subplots(figsize=(FIG_W, 0.8 * FIG_W))
for k in COND_NAMES:
    m = cond_all[order] == k
    ax.scatter(emb[order][m, 0], emb[order][m, 1], s=2.5, color=COND_C[k], alpha=0.6, lw=0, rasterized=True, label=k)
ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2"); ax.set_xticks([]); ax.set_yticks([]); ax.tick_params(top=False, right=False)
leg = ax.legend(loc="lower right", frameon=True, markerscale=4, handletextpad=0.3, title="Sky condition")
for h in leg.legend_handles: h.set_alpha(1)
save_fig(fig, f"fig_vae_latent_umap_all{SFX}"); plt.close(fig)
print("DONE fig9-10 all")

# ---- Latent-space regime structure (numbers quoted in Section 5.2) ----
# Posterior means of all Dark / Moon / Twilight exposures, standardized by the Dark+Moon mean and
# std so the two low-variance coordinates (z3, z8) are not ignored by the Euclidean distance.
# (1) Dark vs Moon separability: k-NN accuracy under 5-fold cross-validation.
# (2) Twilight placement: fraction of each Twilight exposure's k nearest Dark+Moon neighbours that
#     are Moon; "Dark-like" if < 0.5, "Moon-like" if > 0.5, "mixed" if within [0.2, 0.8].
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
D, M, T = Z["Dark"], Z["Moon"], Z["Twilight"]
X = np.vstack([D, M]); y = np.r_[np.zeros(len(D)), np.ones(len(M))]
mu, sd = X.mean(0), X.std(0) + 1e-9
Xs, Ts = (X - mu) / sd, (T - mu) / sd
print("\nLatent-space regime structure (posterior means, all exposures):")
print("  regime medians (Moon-Dark, Twilight-Dark) in units of the Dark std, per coordinate:")
for i in range(D.shape[1]):
    s = D[:, i].std()
    print(f"    z{i+1}: {(np.median(M[:,i]) - np.median(D[:,i]))/s:+.2f}  {(np.median(T[:,i]) - np.median(D[:,i]))/s:+.2f}   (Dark std {s:.3f})")
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for k in (10, 15, 25):
    acc = cross_val_score(KNeighborsClassifier(k), Xs, y, cv=cv).mean()
    p = KNeighborsClassifier(k).fit(Xs, y).predict_proba(Ts)[:, 1]
    print(f"  k={k:2d}: Dark/Moon CV accuracy {acc:.3f} | Twilight: {100*np.mean(p < 0.5):.0f}% Dark-like, "
          f"{100*np.mean(p > 0.5):.0f}% Moon-like, {100*np.mean((p >= 0.2) & (p <= 0.8)):.0f}% mixed")
