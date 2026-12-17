# Step 1: verify the exposure lists, split overlaps, eclipse handling, measurement windows and the
# June 2021 excision before any figure is built. Writes tables/verification.txt and tables/splits.csv.
from rev_common import *
from desisky.data._spectral import LINE_BANDS
out = []
def say(s=""):
    print(s, flush=True); out.append(s)

m = meta_train
say("== working sample ==")
say(f"{len(m):,} exposures, nights {m.NIGHT.min()}-{m.NIGHT.max()}; regimes: " +
    ", ".join(f"{k} {int((REGIME_OF == k).sum()):,}" for k in REGIMES + ["unassigned"]))
masks = np.stack([VARIANT_FILTERS[k](m).to_numpy() for k in REGIMES]); assert masks.sum(0).max() == 1
un = REGIME_OF == "unassigned"
say("unassigned exposures by the cut that excludes them (first match):")
sa, ma = m.SUNALT.to_numpy(), m.MOONALT.to_numpy()
why = np.select(
    [~(m.TRANSPARENCY_GFA.to_numpy() > 0), (sa < -20) & (ma >= -5) & (ma <= 5), (sa < -20) & (ma > 5) & (m.MOONFRAC.to_numpy() <= 0.5),
     (sa < -20) & (ma > 5) & (m.MOONSEP.to_numpy() > 90), (sa >= -20) & (ma > -5), (sa >= -20) & (m.SUNSEP.to_numpy() > 110)],
    ["TRANSPARENCY_GFA<=0 or missing", "night, -5<=MOONALT<=5", "moon up, MOONFRAC<=0.5", "moon up, MOONSEP>90",
     "SUNALT>=-20 with MOONALT>-5", "twilight, SUNSEP>110"], default="other")
for k, v in pd.Series(why[un]).value_counts().items(): say(f"   {k:32s} {v:5d}")

say("\n== splits ==")
vae_tr, vae_va = vae_split()
split = pd.DataFrame({"EXPID": m.EXPID, "NIGHT": m.NIGHT, "regime": REGIME_OF, "vae": "train", "ldm": "", "mlp": "",
                      "ECLIPSE_FRAC": m.ECLIPSE_FRAC})
split.loc[vae_va, "vae"] = "val"
say(f"shared InfoVAE: {len(vae_tr):,} train / {len(vae_va):,} val over the full sample (incl. unassigned); val by regime: " +
    ", ".join(f"{k} {int((REGIME_OF[vae_va] == k).sum())}" for k in REGIMES + ["unassigned"]))
for kind in REGIMES:
    tr, va, _, _ = ldm_split(kind)
    split.loc[tr, "ldm"] = "train"; split.loc[va, "ldm"] = "val"
    n_reg = int((REGIME_OF == kind).sum())
    in_vae_tr = int(np.isin(va, vae_tr).sum()); in_vae_va = int(np.isin(va, vae_va).sum())
    tr_in_vae_va = int(np.isin(tr, vae_va).sum())
    say(f"{REGIME_LABEL[kind]:8s} LDM: {len(tr):,} train / {len(va)} val ({n_reg - len(tr) - len(va)} of {n_reg:,} dropped for non-finite conditioning); "
        f"LDM-val in VAE-train {in_vae_tr} ({100 * in_vae_tr / len(va):.1f}%), in VAE-val {in_vae_va}; LDM-train in VAE-val {tr_in_vae_va}")
mm, bb_tr, bb_va = bb_split()
row_of = pd.Series(np.arange(len(m)), index=m.EXPID.to_numpy())
split.loc[row_of[mm.EXPID.iloc[bb_tr]].to_numpy(), "mlp"] = "train"; split.loc[row_of[mm.EXPID.iloc[bb_va]].to_numpy(), "mlp"] = "val"
moon = split[split.regime == "moon"]
say(f"broadband MLP: {len(bb_tr):,} train / {len(bb_va):,} val (torch random_split seed 42, 30%), same {len(mm):,} Moon exposures as the Moon LDM")
say("   Moon exposures by (MLP split, Moon LDM split):\n" + pd.crosstab(moon.mlp, moon.ldm).to_string().replace("\n", "\n   "))
for name, path in (("VAE", VAE_LOA), ("MLP", BB_LOA), *[(f"LDM {k}", LDM_LOA[k]) for k in REGIMES]):
    t = header(path)["training"]
    say(f"   {name:12s} {path:24s} epoch {t.get('epoch')}, " + ", ".join(f"{k}={t[k]:.4g}" for k in ("val_loss", "test_loss", "train_loss") if isinstance(t.get(k), (int, float))))
split.to_csv(f"{TABLES}/splits.csv", index=False)

say("\n== eclipse-affected exposures (ECLIPSE_FRAC > 0) ==")
ecl = split[split.ECLIPSE_FRAC > 0]
say(f"{len(ecl)} exposures on nights {sorted(ecl.NIGHT.unique())}; by regime: {ecl.regime.value_counts().to_dict()}")
say("   regime x Moon-LDM split x MLP split x VAE split:")
say("   " + ecl.groupby(["regime", "ldm", "mlp", "vae"]).size().to_string().replace("\n", "\n   "))
say("   EXPIDs in the Moon LDM validation set: " + str(ecl[(ecl.ldm == "val") & (ecl.regime == "moon")].EXPID.tolist()))
say("   EXPIDs in the MLP validation set: " + str(ecl[ecl.mlp == "val"].EXPID.tolist()))
say("   => train_ldm.py's Moon filter has no eclipse cut: the Moon LDM was trained/validated WITH these exposures,\n"
    "      contrary to the draft (\"we exclude eclipse affected exposures from its training and validation samples\").")

say("\n== airglow windows (measurement routine) ==")
for k, d in LINE_BANDS.items():
    side = "flanking" if d["cont1"][1] <= d["band"][0] and d["cont2"][0] >= d["band"][1] else "BOTH BLUEWARD" if d["cont2"][1] <= d["band"][0] else "other"
    say(f"   {k:8s} band {d['band']}, continuum {d['cont1']} + {d['cont2']}  [{side}]")
say("   OH(7-2): both continuum windows are blueward of the band; the linear continuum is extrapolated across it.")

say("\n== June 2021 ==")
j = m[(m.NIGHT // 100) == 202106]
say(f"working sample retains {len(j)} June 2021 exposures on nights {sorted(j.NIGHT.unique() % 100)}; "
    f"none on June 4-12: {int(((j.NIGHT % 100 >= 4) & (j.NIGHT % 100 <= 12)).sum()) == 0}")

say("\n== units ==")
say("flux_clean.npy: 1e-17 erg s^-1 cm^-2 A^-1 arcsec^-2 (surface brightness); integrated intensities drop A^-1;")
say("compute_broadband_mags: Bessell V, DECam g/r/z AB mag arcsec^-2; metadata V,g,r,z == SKY_MAG_*_SPEC: " +
    str(all(np.allclose(m[b], m[f'SKY_MAG_{b.upper()}_SPEC'], equal_nan=True) for b in BANDS)))
open(f"{TABLES}/verification.txt", "w").write("\n".join(out) + "\n")
print("DONE s1_verify")
