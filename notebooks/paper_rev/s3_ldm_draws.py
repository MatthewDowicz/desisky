# Step 2 (generation): conditional LDM draws for the three regimes' LDM validation exposures and
# their ten observables. Everything downstream (Figs. 6-8, A2, A3, rank statistics) reads the cache.
#   pop_{kind}.npz : one draw per exposure (seed 42, as old Figs. 13-14)       -> marginals / EMD
#   ens_{kind}.npz : 100 draws per exposure (seed 2026, as old Figs. 17-18)    -> ranks, trends (draws 0-3)
#   fig6_example.npz : 100 fixed-metadata draws (seed 2026) for the representative Dark exposure
from rev_common import *
import time
SEED_POP, K_ENS, SEED_ENS, SEED_ONE, K_ONE, NUM_STEPS, COND_PCT = 42, 100, 2026, 2026, 100, 50, (1, 99)

for kind in REGIMES:
    t0 = time.time()
    meta_k, flux_k, cond_k, n_train = regime_split(kind)
    N = len(meta_k); sampler = loa_sampler(kind, NUM_STEPS)
    obs = features(flux_k)
    pop = sample_batched(sampler, cond_k, SEED_POP)
    np.savez(f"{CACHE}/pop_{kind}.npz", expid=meta_k.EXPID.to_numpy(), obs=obs, gen=features(pop),
             neg_pix_frac=float((pop < 0).mean()), seed=SEED_POP, num_steps=NUM_STEPS)
    if kind == "dark": np.save(f"{CACHE}/pop_dark_flux.npy", pop.astype(np.float32))
    ens = sample_batched(sampler, np.repeat(cond_k, K_ENS, axis=0), SEED_ENS)
    draws = features(ens).reshape(N, K_ENS, len(FEAT_KEYS))
    np.savez(f"{CACHE}/ens_{kind}.npz", expid=meta_k.EXPID.to_numpy(), obs=obs, draws=draws, cond=cond_k,
             seed=SEED_ENS, num_steps=NUM_STEPS)
    print(f"{kind:9s} {n_train} train / {N} val; {len(ens):,} ensemble draws; non-finite obs per feature "
          f"{np.sum(~np.isfinite(obs), axis=0)}, draws {np.sum(~np.isfinite(draws), axis=(0, 1))}; {time.time() - t0:.0f} s", flush=True)

    if kind == "dark":
        # Representative exposure, same rule as old Figs. 11-12 (v2): conditioning inside the central
        # 98% of the Dark training distribution for every variable, and 100-draw ensemble-median
        # offsets in the ten observables jointly closest to the population medians of those offsets
        # (each normalised by the population 16-84% half-width).
        cols = CONDITIONING_COLS["dark"]
        sub = meta_train[VARIANT_FILTERS["dark"](meta_train)]
        lo, hi = np.nanpercentile(sub[cols].to_numpy(float), COND_PCT, axis=0)
        typical = ((cond_k >= lo) & (cond_k <= hi)).all(axis=1)
        dflux = 100 * (10 ** (-0.4 * (np.median(draws[:, :, :4], axis=1) - obs[:, :4])) - 1)
        dline = 100 * (np.median(draws[:, :, 4:], axis=1) / obs[:, 4:] - 1)
        D = np.column_stack([dflux, dline])
        med = np.nanmedian(D, axis=0); hw = 0.5 * (np.nanpercentile(D, 84, axis=0) - np.nanpercentile(D, 16, axis=0))
        score = np.nansum(np.abs((D - med) / hw), axis=1); score[~typical | ~np.isfinite(D).all(1)] = np.inf
        i_one = int(np.argmin(score)); row = meta_k.iloc[i_one]
        print(f"Fig. 6 exposure: val row {i_one}, EXPID {int(row.EXPID)}, NIGHT {int(row.NIGHT)}, OBSALT {row.OBSALT:.1f}, "
              f"TRANSP {row.TRANSPARENCY_GFA:.2f}; {typical.sum()} of {N} have typical conditioning; score {score[i_one]:.2f}", flush=True)
        flux_one = sample_batched(sampler, np.repeat(cond_k[i_one:i_one + 1], K_ONE, axis=0), SEED_ONE)
        np.savez(f"{CACHE}/fig6_example.npz", flux_one=flux_one, real=flux_k[i_one], expid=int(row.EXPID), night=int(row.NIGHT),
                 val_row=i_one, cond=cond_k[i_one], cond_cols=np.array(cols), pop_offset_median=med, pop_offset_hw=hw)
    del ens, pop
print("DONE s3_ldm_draws")
