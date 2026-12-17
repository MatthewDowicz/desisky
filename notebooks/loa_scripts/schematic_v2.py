# desisky workflow schematic, v2: loss labels name the actual objectives (InfoVAE-MMD, EDM weighted denoising)
# and Phase 2 shows the noising / denoising step explicitly.
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

W, H = 19.0, 8.15
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
GREEN = ("#e3efd9", "#7aab6c"); TAN = ("#ece5d3", "#a8925f"); BLUE = ("#dbe6f6", "#6f8fc9")
PURPLE = ("#e7dcf0", "#9b7fc0"); ORANGE = ("#fbe8c6", "#d9a03c")
INK, GREY, RED = "#222222", "#555555", "#b3443e"

def box(x, y, w, h, title, sub, col, dashed=False):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0,rounding_size=0.14",
                                fc=col[0], ec=col[1], lw=2.0, ls=(0, (5, 3)) if dashed else "-"))
    ax.text(x, y + 0.16, title, ha="center", va="center", fontsize=14, fontweight="bold", color=INK)
    ax.text(x, y - 0.18, sub, ha="center", va="center", fontsize=12, color=GREY)

def arrow(x0, y0, x1, y1, label=None, color=INK, lw=1.6, lx=0.12):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16, color=color, lw=lw, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x0 + x1)/2 + lx, (y0 + y1)/2, label, ha="left", va="center", fontsize=12, style="italic", color=GREY)

def panel(x0, x1, title):
    ax.add_patch(FancyBboxPatch((x0, 0.2), x1 - x0, H - 0.4, boxstyle="round,pad=0,rounding_size=0.25", fc="none", ec="#9a9a9a", lw=1.6, ls=(0, (6, 4))))
    ax.text(x0 + 0.18, H - 0.48, title, ha="left", va="center", fontsize=15, fontweight="bold", color="#333333")

def loss_label(x, y, title, lines):
    ax.text(x, y + 0.42, title, ha="left", va="center", fontsize=13, fontweight="bold", color=RED)
    for k, s in enumerate(lines):
        ax.text(x, y + 0.05 - 0.37 * k, s, ha="left", va="center", fontsize=12.5, color=RED)

BW, BH = 3.3, 0.85
ys = [6.85, 5.5, 4.15, 2.8, 1.45]

# ---------------- Phase 1 ----------------
panel(0.15, 6.35, "Phase 1 — InfoVAE training")
x = 2.2
box(x, ys[0], BW, BH, "Sky spectrum", r"$\mathbf{x}$, 7,781 pixels", GREEN)
box(x, ys[1], BW, BH, "Encoder", r"$q_\phi(\mathbf{z}\,|\,\mathbf{x})$", TAN)
box(x, ys[2], BW, BH, "Latent sample", r"$\mathbf{z}=\boldsymbol{\mu}+\boldsymbol{\sigma}\odot\boldsymbol{\epsilon}$, 8-D", BLUE)
box(x, ys[3], BW, BH, "Decoder", "Reconstruct", TAN)
box(x, ys[4], BW, BH, "Reconstructed spectrum", r"$\hat{\mathbf{x}}$, 7,781 pixels", GREEN)
for i in range(4):
    arrow(x, ys[i] - BH/2, x, ys[i+1] + BH/2, label=["", "", "decode", ""][i])
xr = 4.45
ax.plot([x + BW/2, xr, xr, x + BW/2 + 0.02], [ys[4], ys[4], ys[0], ys[0]], color=RED, lw=1.8)
ax.add_patch(FancyArrowPatch((xr, ys[0]), (x + BW/2 + 0.02, ys[0]), arrowstyle="-|>", mutation_scale=16, color=RED, lw=1.8))
# MMD compares the latent batch with the prior: tick from the latent box to the loss line
ax.plot([x + BW/2, xr], [ys[2], ys[2]], color=RED, lw=1.8, ls=(0, (3, 2)))
loss_label(xr + 0.12, ys[2] + 0.1, "InfoVAE loss",
           [r"$\mathcal{L}_{\rm rec}(\mathbf{x},\hat{\mathbf{x}})$",
            r"$+\ \beta\,\mathcal{L}_{\rm KL}$",
            r"$+\ (\lambda-\beta)\,\mathcal{L}_{\rm MMD}$"])

# ---------------- Phase 2 ----------------
panel(6.55, 14.25, "Phase 2 — LDM training  (VAE frozen)")
x = 11.2
box(x, ys[0], BW, BH, "Sky spectrum", r"$\mathbf{x}$, 7,781 pixels", GREEN)
box(x, ys[1], BW, BH, "Encoder", r"$q_\phi(\mathbf{z}\,|\,\mathbf{x})$", TAN, dashed=True)
box(x, ys[2], BW, BH, "Latent sample", r"$\mathbf{z}$, 8-D", BLUE)
box(x, ys[3], BW, BH, "Denoiser", r"$D_\theta(\mathbf{z}+\sigma\boldsymbol{\epsilon};\,\sigma,\mathbf{c})$", PURPLE)
box(x, ys[4], BW, BH, "Denoised latent", r"$\hat{\mathbf{z}}$, 8-D", BLUE)
for i in range(4):
    arrow(x, ys[i] - BH/2, x, ys[i+1] + BH/2, label=["", "", r"$+\,\sigma\boldsymbol{\epsilon}$", "denoise"][i])
box(7.7, ys[3], 2.3, BH, "Sky conditions", r"$\mathbf{c}$", ORANGE)
arrow(7.7 + 1.15, ys[3], x - BW/2, ys[3], color=INK)
ax.text(9.2, ys[3] + 0.22, "cond", ha="center", va="center", fontsize=12, style="italic", color=GREY)
xr = 13.15
ax.plot([x + BW/2, xr, xr], [ys[4], ys[4], ys[2]], color=RED, lw=1.8)
ax.add_patch(FancyArrowPatch((xr, ys[2]), (x + BW/2 + 0.02, ys[2]), arrowstyle="-|>", mutation_scale=16, color=RED, lw=1.8))
loss_label(xr + 0.12, ys[3] + 0.12, "EDM loss",
           [r"$\lambda(\sigma)\,\|D_\theta - \mathbf{z}\|^2$",
            r"$\ln\sigma\sim\mathcal{N}(P_{\rm mean},P_{\rm std}^2)$"])

# ---------------- Phase 3 ----------------
panel(14.45, 18.85, "Phase 3 — Inference  (all frozen)")
x = 16.65
box(x, ys[0], 2.9, BH, "Sky conditions", r"$\mathbf{c}$", ORANGE)
box(x, ys[1], 2.9, BH, "LDM sampler", "Heun, 50 steps", PURPLE, dashed=True)
box(x, ys[2], 2.9, BH, "Generated latent", "8-D", BLUE)
box(x, ys[3], 2.9, BH, "Decoder", "Reconstruct", TAN, dashed=True)
box(x, ys[4], 2.9, BH, "Generated spectrum", "7,781 pixels", GREEN)
for i in range(4):
    arrow(x, ys[i] - BH/2, x, ys[i+1] + BH/2, label=["cond", "sample", "decode", ""][i])

for ext in ("png", "pdf"):
    fig.savefig(f"/home/mdowicz/desisky/notebooks/fig_desisky_schematic_v2.{ext}", dpi=100 if ext == "png" else None, bbox_inches="tight", facecolor="white")
print("saved")
