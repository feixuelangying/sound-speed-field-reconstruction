import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.85,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

data = np.load(os.path.join(BASE_DIR, "output_depth_slices.npz"))
slices = [
    (data["cs_shallow"], float(data["depth_shallow"][0])),
    (data["cs_mid"], float(data["depth_mid"][0])),
    (data["cs_deep"], float(data["depth_deep"][0])),
]

fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.05), sharey=True)
fig.subplots_adjust(left=0.08, right=0.98, bottom=0.28, top=0.89, wspace=0.18)

for idx, (ax, (field, depth_m)) in enumerate(zip(axes, slices)):
    vmin = float(np.nanpercentile(field, 2))
    vmax = float(np.nanpercentile(field, 98))
    im = ax.imshow(
        field,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        origin="lower",
        extent=(128.0, 134.0, 16.0, 22.0),
        aspect="equal",
        interpolation="bicubic",
    )
    ny, nx = field.shape
    ax.contour(
        np.linspace(128.0, 134.0, nx),
        np.linspace(16.0, 22.0, ny),
        field,
        levels=5,
        colors=["#FFFFFF"],
        linewidths=0.45,
        alpha=0.50,
    )
    ax.set_xlim(128.0, 134.0)
    ax.set_ylim(16.0, 22.0)
    ax.set_xticks([128, 130, 132, 134])
    ax.set_xticklabels(["128°E", "130°E", "132°E", "134°E"], fontsize=8.2)
    ax.set_yticks([16, 18, 20, 22])
    if idx == 0:
        ax.set_yticklabels(["16°N", "18°N", "20°N", "22°N"], fontsize=8.2)
        ax.set_ylabel("Latitude", fontsize=9.2, labelpad=4)
    ax.set_xlabel("Longitude", fontsize=9.2, labelpad=3)
    ax.set_title(f"$z = {int(round(depth_m))}$ m", fontsize=9.5, pad=5)

    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.055, pad=0.24, aspect=18)
    cb.ax.tick_params(labelsize=7.8, direction="out", width=0.7, length=2.6)
    cb.set_label("Sound speed (m/s)", fontsize=8.4, labelpad=2.5)
    cb.outline.set_edgecolor("#000000")
    cb.outline.set_linewidth(0.75)

out_path = os.path.join(BASE_DIR, "output_depth_slices.png")
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
