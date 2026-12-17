# Figures 17-18 with the Loa checkpoints: PIT histograms (broadband + airglow) for all three regimes.
import sys; sys.path.insert(0, '/tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad')
from loa_common import *
K_PIT, PIT_SEED, NUM_STEPS = 100, 2026, 50
REGIMES = ["dark", "moon", "twilight"]; REGIME_LABEL = {"dark": "Dark", "moon": "Moon", "twilight": "Twilight"}; NBINS = 10
pit_obs, pit_draws, pit_obs_lines, pit_draws_lines, pit_n = {}, {}, {}, {}, {}
for kind in REGIMES:
    meta_k, flux_k, cond_k, n_train = regime_split(kind)
    gen_k = sample_batched(loa_sampler(kind, NUM_STEPS), np.repeat(cond_k, K_PIT, axis=0), PIT_SEED)
    pit_n[kind] = len(meta_k)
    pit_obs[kind] = compute_broadband_mags(wl, flux_k)
    pit_draws[kind] = compute_broadband_mags(wl, gen_k).reshape(len(meta_k), K_PIT, 4)
    pit_obs_lines[kind] = measure_airglow_intensities(wl, flux_k)[LINE_KEYS].to_numpy()
    pit_draws_lines[kind] = measure_airglow_intensities(wl, gen_k)[LINE_KEYS].to_numpy().reshape(len(meta_k), K_PIT, len(LINE_KEYS))
    print(f"{kind:9s} {n_train} train / {len(meta_k)} held-out, {len(gen_k):,} draws, nights {meta_k.NIGHT.min()}-{meta_k.NIGHT.max()}", flush=True)
np.savez(f"{SCRATCH}/pit_loa.npz", **{f"obs_{k}": v for k, v in pit_obs.items()}, **{f"draws_{k}": v for k, v in pit_draws.items()},
         **{f"obsl_{k}": v for k, v in pit_obs_lines.items()}, **{f"drawsl_{k}": v for k, v in pit_draws_lines.items()})

fig, axes = plt.subplots(3, 4, figsize=(FIG_W, 0.78 * FIG_W), sharex=True, sharey="row"); rows = []
for i, kind in enumerate(REGIMES):
    for j, band in enumerate(BANDS):
        ax = axes[i, j]; o, d = pit_obs[kind][:, j], pit_draws[kind][:, :, j]
        ok = np.isfinite(o) & np.all(np.isfinite(d), axis=1); o, d = o[ok], d[ok]
        ax.hist(pit_values(o, d), bins=np.linspace(0, 1, NBINS + 1), density=True, color=C_GEN, alpha=0.7, lw=0)
        ax.axhline(1.0, color="k", ls=(0, (4, 2)), lw=0.7); ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.tick_params(length=2)
        if i == 0: ax.set_title(f"${band}$", pad=4)
        if j == 0: ax.set_ylabel(REGIME_LABEL[kind])
        if i == 2: ax.set_xlabel("PIT")
        rows.append(dict(regime=kind, band=band, n=int(ok.sum()), cov68=float(coverage(o, d, 0.68)), cov95=float(coverage(o, d, 0.95)),
                         pit_mean=float(np.mean(pit_values(o, d))), pit_std=float(np.std(pit_values(o, d))),
                         dec_low=float(np.mean(pit_values(o, d) < 0.1)), dec_high=float(np.mean(pit_values(o, d) >= 0.9))))
for ax in axes.ravel(): ax.set_ylim(0, None)
fig.text(0.005, 0.5, "Density", rotation=90, va="center", ha="left", fontsize=9)
fig.subplots_adjust(hspace=0.22, wspace=0.12, left=0.11, right=0.99, top=0.93, bottom=0.11)
save_fig(fig, f"fig_ldm_pit_all{SFX}"); plt.close(fig)
print(f"Calibrated reference with K={K_PIT}: cov68 = {expected_coverage(K_PIT, .68):.2f}, cov95 = {expected_coverage(K_PIT, .95):.2f}  (uniform PIT: mean 0.5, std 0.289)")
print(pd.DataFrame(rows).round(3).to_string(index=False))

fig, axes = plt.subplots(3, 6, figsize=(FIG_W, 0.55 * FIG_W), sharex=True, sharey="row"); rows = []
for i, kind in enumerate(REGIMES):
    for j, name in enumerate(LINE_SHORT):
        ax = axes[i, j]; o, d = pit_obs_lines[kind][:, j], pit_draws_lines[kind][:, :, j]
        ok = np.isfinite(o) & np.all(np.isfinite(d), axis=1); o, d = o[ok], d[ok]
        ax.hist(pit_values(o, d), bins=np.linspace(0, 1, NBINS + 1), density=True, color=C_GEN, alpha=0.7, lw=0)
        ax.axhline(1.0, color="k", ls=(0, (4, 2)), lw=0.7); ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.tick_params(length=2, labelsize=7)
        if i == 0: ax.set_title(name, pad=4, fontsize=8)
        if j == 0: ax.set_ylabel(REGIME_LABEL[kind])
        if i == 2: ax.set_xlabel("PIT")
        rows.append(dict(regime=kind, feature=LINE_KEYS[j], n=int(ok.sum()), cov68=float(coverage(o, d, 0.68)), cov95=float(coverage(o, d, 0.95)),
                         pit_mean=float(np.mean(pit_values(o, d))), pit_std=float(np.std(pit_values(o, d))),
                         dec_low=float(np.mean(pit_values(o, d) < 0.1)), dec_high=float(np.mean(pit_values(o, d) >= 0.9))))
for ax in axes.ravel(): ax.set_ylim(0, None)
fig.text(0.005, 0.5, "Density", rotation=90, va="center", ha="left", fontsize=9)
fig.subplots_adjust(hspace=0.25, wspace=0.18, left=0.09, right=0.99, top=0.91, bottom=0.14)
save_fig(fig, f"fig_ldm_pit_airglow{SFX}"); plt.close(fig)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("DONE fig17-18")
