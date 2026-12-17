# Fig. 3: three-stage workflow, drawn at final size with the shared palette. Labels follow the code:
#   vae_loss_infovae      : L_rec (MSE) + beta L_KL + (lam - beta) L_MMD, latent sampled as mu + sigma * eps
#   train_ldm.py          : frozen encoder, one *sampled* latent per training spectrum (not the posterior mean)
#   ldm_trainer.edm_loss  : lambda(sigma) ||D_theta(z + sigma n; sigma, c) - z||^2, ln sigma ~ N(P_mean, P_std^2)
#   LatentDiffusionSampler: Heun sampler (50 steps here), frozen decoder
#   s2_vae.py             : the reconstruction test decodes the posterior mean
from rev_common import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

W, H = FIG_W, 3.72
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
INK, SUB = "#1A1A1A", "#444444"
def tint(c, a): return tuple(1 - a * (1 - v) for v in matplotlib.colors.to_rgb(c))
DATA = (C_MEAS_FILL, C_MEAS)                       # measured DESI spectra
VAE = (tint(C_VAE, 0.28), C_VAE)                   # shared InfoVAE modules
LAT = ("white", C_VAE)                             # latent vectors
COND = ("#F3F3F3", C_GUIDE)                        # metadata / noise inputs
LDM = ("white", "#555555")                         # regime denoisers (regime chips drawn on top)

def box(x, y, w, h, title, sub, col, frozen=False, fs=6.9):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=col[0], ec=col[1],
                                lw=1.0, ls=(0, (3, 1.6)) if frozen else "-", zorder=2))
    if sub:
        ax.text(x, y + 0.075, title, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold", zorder=3)
        ax.text(x, y - 0.085, sub, ha="center", va="center", fontsize=fs - 0.6, color=SUB, zorder=3)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold", zorder=3)
def arrow(x0, y0, x1, y1, label=None, dx=0.05, **kw):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, color=INK, lw=0.8, shrinkA=0, shrinkB=0, zorder=1, **kw))
    if label: ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2, label, ha="left", va="center", fontsize=6, style="italic", color=SUB)
def panel(x0, x1, num, title, sub):
    ax.add_patch(FancyBboxPatch((x0, 0.04), x1 - x0, H - 0.08, boxstyle="round,pad=0,rounding_size=0.08", fc="none", ec="#9A9A9A", lw=0.7, zorder=0))
    ax.text(x0 + 0.08, H - 0.19, f"{num}  {title}", ha="left", va="center", fontsize=7.6, fontweight="bold", color=INK)
    ax.text(x0 + 0.08, H - 0.36, sub, ha="left", va="center", fontsize=6.3, color=SUB)
def chips(x, y, s=0.075, gap=0.035, vertical=False):
    """Three regime-coloured squares (Dark, Moon, Twilight) centred on (x, y), in a row or a column (Dark on top)."""
    o = (3 * s + 2 * gap) / 2
    for i, k in enumerate(REGIMES):
        xy = (x - s / 2, y + o - s - i * (s + gap)) if vertical else (x - o + i * (s + gap), y - s / 2)
        ax.add_patch(Rectangle(xy, s, s, fc=REGIME_COLORS[k], ec="none", zorder=4))
def objective(x, y, name, lines):
    ax.text(x, y, name, ha="center", va="center", fontsize=6.7, fontweight="bold", color=INK)
    for i, s in enumerate(lines): ax.text(x, y - 0.165 * (i + 1), s, ha="center", va="center", fontsize=6.9, color=INK)

GAP = 0.06; PW = (W - 0.04 - 2 * GAP) / 3; X0 = [0.02 + i * (PW + GAP) for i in range(3)]; XC = [x + PW / 2 for x in X0]
BH = 0.36; BW = PW - 0.22
Y = [2.98, 2.42, 1.86, 1.30, 0.74]

# ---- stage 1: shared InfoVAE ----
panel(X0[0], X0[0] + PW, 1, "Shared InfoVAE training", "all regimes together")
x = XC[0]
box(x, Y[0], BW, BH, "DESI sky spectrum $\\mathbf{x}$", "7,781 pixels", DATA)
box(x, Y[1], BW, BH, "Encoder", r"$\mathbf{x}\rightarrow\boldsymbol{\mu}_\phi,\ \boldsymbol{\sigma}_\phi$", VAE)
box(x, Y[2], BW, BH, "Sampled latent (8-D)", r"$\mathbf{z}=\boldsymbol{\mu}_\phi+\boldsymbol{\sigma}_\phi\odot\boldsymbol{\epsilon}$", LAT)
box(x, Y[3], BW, BH, "Decoder", r"$\mathbf{z}\rightarrow\hat{\mathbf{x}}$", VAE)
for i in range(3): arrow(x, Y[i] - BH / 2, x, Y[i + 1] + BH / 2)
objective(x, 0.90, "InfoVAE objective", [r"$\mathcal{L}_{\rm rec}(\mathbf{x},\hat{\mathbf{x}})+\beta\,\mathcal{L}_{\rm KL}+(\lambda-\beta)\,\mathcal{L}_{\rm MMD}$"])
ax.text(x, 0.40, "Reconstruction test (Figs. 4–5):\ndecode the posterior mean, $\\mathbf{z}=\\boldsymbol{\\mu}_\\phi$", ha="center", va="center",
        fontsize=6.3, color=SUB, style="italic", linespacing=1.3)

# ---- stage 2: regime latent diffusion models ----
panel(X0[1], X0[1] + PW, 2, "Regime LDM training", "InfoVAE frozen; one denoiser per regime")
x = XC[1]; wl_, wr_ = 0.52 * BW, 0.42 * BW; xl, xr = x - BW / 2 + wl_ / 2, x + BW / 2 - wr_ / 2
box(xl, Y[0], wl_, BH, "Spectra $\\mathbf{x}$", "one regime", DATA)
box(xr, Y[0], wr_, BH, "Metadata $\\mathbf{c}$", "that regime", COND)
box(xl, Y[1], wl_, BH, "Frozen encoder", r"$\boldsymbol{\mu}_\phi,\ \boldsymbol{\sigma}_\phi$", VAE, frozen=True)
box(xl, Y[2], wl_, BH, "Sampled latent", r"$\mathbf{z}=\boldsymbol{\mu}_\phi+\boldsymbol{\sigma}_\phi\odot\boldsymbol{\epsilon}$", LAT, fs=6.6)
box(x, Y[3], BW, BH, r"Denoiser  $D_\theta(\mathbf{z}+\sigma\mathbf{n};\ \sigma,\mathbf{c})$", "", LDM)
chips(x, Y[3] - BH / 2 - 0.085); ax.text(x, Y[3] - BH / 2 - 0.20, "Dark, Moon, Twilight", ha="center", va="center", fontsize=6, color=SUB)
arrow(xl, Y[0] - BH / 2, xl, Y[1] + BH / 2); arrow(xl, Y[1] - BH / 2, xl, Y[2] + BH / 2)
arrow(xl, Y[2] - BH / 2, xl, Y[3] + BH / 2, label=r"add noise $\sigma\mathbf{n}$")
arrow(xr, Y[0] - BH / 2, xr, Y[3] + BH / 2, label="condition", dx=-0.47)
objective(x, 0.66, "Noise-weighted EDM objective",
          [r"$\lambda(\sigma)\,\Vert D_\theta(\mathbf{z}+\sigma\mathbf{n};\sigma,\mathbf{c})-\mathbf{z}\Vert^2$", r"$\ln\sigma\sim\mathcal{N}(P_{\rm mean},P_{\rm std}^2)$"])

# ---- stage 3: conditional generation ----
panel(X0[2], X0[2] + PW, 3, "Conditional generation", "all weights frozen")
x = XC[2]; xl, xr = x - BW / 2 + wl_ / 2, x + BW / 2 - wr_ / 2
YG = [2.98, 2.36, 1.74, 1.12, 0.50]
box(xl, YG[0], wl_, BH, "Gaussian noise", r"$\mathcal{N}(0,\sigma_{\max}^2\mathbf{I})$", COND)
box(xr, YG[0], wr_, BH, "Metadata $\\mathbf{c}$", "requested", COND)
box(x, YG[1], BW, BH, "Regime denoiser $D_\\theta$", "Heun sampler, 50 steps", LDM, frozen=True)
chips(x - BW / 2 + 0.11, YG[1], s=0.065, gap=0.03, vertical=True)
box(x, YG[2], BW, BH, "Generated latent (8-D)", "", LAT)
box(x, YG[3], BW, BH, "Frozen decoder", r"latent $\rightarrow$ spectrum", VAE, frozen=True)
box(x, YG[4], BW, BH, "Generated sky spectrum", "7,781 pixels", LDM)
chips(x - BW / 2 + 0.11, YG[4], s=0.065, gap=0.03, vertical=True)
arrow(xl, YG[0] - BH / 2, xl, YG[1] + BH / 2); arrow(xr, YG[0] - BH / 2, xr, YG[1] + BH / 2)
for i in range(1, 4): arrow(x, YG[i] - BH / 2, x, YG[i + 1] + BH / 2)

for ext in ("pdf", "png"): fig.savefig(f"{FIGS}/fig03_workflow.{ext}", dpi=300 if ext == "pdf" else 200, facecolor="white")
print("saved figs/fig03_workflow.pdf\nDONE s6_workflow")
