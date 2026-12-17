# Smoothness of a broadband checkpoint on the Figure 19 pointing grid (mean |second difference| along altitude).
import sys; sys.path.insert(0, '/tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad')
from loa_common import *
ng = 250; zen = np.linspace(0, 90, ng, endpoint=False); az = np.linspace(0, 360, ng)
az2, zen2 = np.meshgrid(az, zen, indexing='ij'); alt2 = 90 - zen2
cs = np.cos(np.radians(45))*np.cos(np.radians(zen2)) + np.cos(np.radians(-az2))*np.sin(np.radians(45))*np.sin(np.radians(zen2))
sep = np.degrees(np.arccos(np.clip(cs, -1, 1))); valid = (sep >= 31) & (sep <= 90) & (alt2 >= 31)
X = np.column_stack([sep.ravel(), alt2.ravel(), np.full(sep.size, 45.), np.full(sep.size, 0.5*(1+np.cos(np.pi*0.25))), np.full(sep.size, 0.95), np.zeros(sep.size)]).astype(np.float32)
for label, path in [("Jura (HF)", None), ("Loa 2000ep lr1e-4", "broadband_moon.eqx"), ("Loa v2 500ep lr1e-3", "broadband_moon_v2.eqx")]:
    m, _ = load_model("broadband", path=path) if path else load_model("broadband")
    V = np.asarray(jax.vmap(m)(jnp.asarray(X)))[:, 0].reshape(sep.shape)
    dd = np.abs(np.diff(V, 2, axis=1)); r = np.nanmean(np.where(valid[:, 1:-1], dd, np.nan))
    print(f"{label:22s} mean |second difference| along altitude: {r:.4f}")
