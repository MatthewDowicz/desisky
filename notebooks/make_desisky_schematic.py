# Draws the three-phase desisky schematic (VAE training, LDM training, inference).
# Run from anywhere: python make_desisky_schematic.py -> notebooks/fig_desisky_schematic.{png,pdf}

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

W, H = 19.0, 8.15
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

# Palette (fill, edge)
GREEN = ("#e3efd9", "#7aab6c"); TAN = ("#ece5d3", "#a8925f"); BLUE = ("#dbe6f6", "#6f8fc9")
PURPLE = ("#e7dcf0", "#9b7fc0"); ORANGE = ("#fbe8c6", "#d9a03c")
INK, GREY, RED = "#222222", "#555555", "#b3443e"

def box(x, y, w, h, title, sub, col, dashed=False):
    p = FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0,rounding_size=0.14",
                       fc=col[0], ec=col[1], lw=2.0, ls=(0, (5, 3)) if dashed else "-")
    ax.add_patch(p)
    ax.text(x, y + 0.16, title, ha="center", va="center", fontsize=14, fontweight="bold", color=INK)
    ax.text(x, y - 0.18, sub, ha="center", va="center", fontsize=12, color=GREY)

def arrow(x0, y0, x1, y1, label=None, color=INK, lw=1.6, lx=0.12):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16,
                                 color=color, lw=lw, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x0 + x1)/2 + lx, (y0 + y1)/2, label, ha="left", va="center",
                fontsize=12, style="italic", color=GREY)

def panel(x0, x1, title):
    ax.add_patch(FancyBboxPatch((x0, 0.2), x1 - x0, H - 0.4, boxstyle="round,pad=0,rounding_size=0.25",
                                fc="none", ec="#9a9a9a", lw=1.6, ls=(0, (6, 4))))
    ax.text(x0 + 0.18, H - 0.48, title, ha="left", va="center", fontsize=15, fontweight="bold", color="#333333")

BW, BH = 3.3, 0.85          # box size
ys = [6.85, 5.5, 4.15, 2.8, 1.45]   # five rows

# ---------------- Phase 1 ----------------
panel(0.15, 6.35, "Phase 1 — VAE Training")
x = 2.2
box(x, ys[0], BW, BH, "Sky spectrum", "7,781 pixels", GREEN)
box(x, ys[1], BW, BH, "VAE encoder", "Compress", TAN)
box(x, ys[2], BW, BH, "Latent space", "8 numbers", BLUE)
box(x, ys[3], BW, BH, "VAE decoder", "Reconstruct", TAN)
box(x, ys[4], BW, BH, "Reconstructed spectrum", "7,781 pixels", GREEN)
for i in range(4):
    arrow(x, ys[i] - BH/2, x, ys[i+1] + BH/2, label=["", "z", "decode", ""][i])
# loss feedback: recon -> spectrum
xr = 4.45
ax.plot([x + BW/2, xr, xr, x + BW/2 + 0.02], [ys[4], ys[4], ys[0], ys[0]], color=RED, lw=1.8)
ax.add_patch(FancyArrowPatch((xr, ys[0]), (x + BW/2 + 0.02, ys[0]), arrowstyle="-|>", mutation_scale=16, color=RED, lw=1.8))
ax.text(xr + 0.12, ys[2], "VAE loss", ha="left", va="center", fontsize=13, fontweight="bold", color=RED)

# ---------------- Phase 2 ----------------
panel(6.55, 14.55, "Phase 2 — LDM Training  (VAE frozen)")
BW2 = 3.05
x = 10.85
box(x, ys[0], BW2, BH, "Sky spectrum", "7,781 pixels", GREEN)
box(x, ys[1], BW2, BH, "VAE encoder", "Compress", TAN, dashed=True)
box(x, ys[2], BW2, BH, "Latent space", "8 numbers", BLUE)
box(x, ys[3], BW2, BH, "LDM", "Conditional generator", PURPLE)
box(x, ys[4], BW2, BH, "Denoised latent", "8 numbers", BLUE)
for i in range(4):
    arrow(x, ys[i] - BH/2, x, ys[i+1] + BH/2, label=["", "z", "+ noise σn", "denoise"][i])
box(7.65, ys[3], 2.0, BH, "Sky conditions", "moon / sun / …", ORANGE)
arrow(7.65 + 1.0, ys[3], x - BW2/2, ys[3], color=INK)
ax.text(8.99, ys[3] + 0.22, "cond", ha="center", va="center", fontsize=12, style="italic", color=GREY)
xr = 12.75
ax.plot([x + BW2/2, xr, xr], [ys[4], ys[4], ys[2]], color=RED, lw=1.8)
ax.add_patch(FancyArrowPatch((xr, ys[2]), (x + BW2/2 + 0.02, ys[2]), arrowstyle="-|>", mutation_scale=16, color=RED, lw=1.8))
ax.text(xr + 0.12, ys[3], "LDM loss", ha="left", va="center", fontsize=13, fontweight="bold", color=RED)

# ---------------- Phase 3 ----------------
panel(14.75, 18.85, "Phase 3 — Inference  (all frozen)")
x = 16.8
box(x, ys[0], 2.75, BH, "Sky conditions", "moon / sun / …", ORANGE)
box(x, ys[1], 2.75, BH, "LDM", "Conditional generator", PURPLE, dashed=True)
box(x, ys[2], 2.75, BH, "Generated latent", "8 numbers", BLUE)
box(x, ys[3], 2.75, BH, "VAE decoder", "Reconstruct", TAN, dashed=True)
box(x, ys[4], 2.75, BH, "Generated spectrum", "7,781 pixels", GREEN)
for i in range(4):
    arrow(x, ys[i] - BH/2, x, ys[i+1] + BH/2, label=["cond", "sample", "decode", ""][i])

for ext in ("png", "pdf"):
    fig.savefig(f"/home/mdowicz/desisky/notebooks/fig_desisky_schematic.{ext}", dpi=100 if ext == "png" else None, bbox_inches="tight", facecolor="white")
