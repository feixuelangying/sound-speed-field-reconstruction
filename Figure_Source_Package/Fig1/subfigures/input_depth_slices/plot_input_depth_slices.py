import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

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

data = np.load(os.path.join(BASE_DIR, "input_depth_slices.npz"))
lon = data["lon"]
lat = data["lat"]
slices = [
    (data["anom_shallow"], float(data["depth_shallow"][0])),
    (data["anom_mid"], float(data["depth_mid"][0])),
    (data["anom_deep"], float(data["depth_deep"][0])),
]

vmax = 6.5
norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.55), sharey=True, constrained_layout=False)
fig.subplots_adjust(left=0.08, right=0.88, bottom=0.19, top=0.87, wspace=0.14)

im = None
for idx, (ax, (field, depth_m)) in enumerate(zip(axes, slices)):
    im = ax.imshow(
        field,
        cmap="RdBu_r",
        norm=norm,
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
        levels=[-4.0, -2.0, 0.0, 2.0, 4.0],
        colors=["#000000"],
        linewidths=0.45,
        alpha=0.42,
    )
    ax.set_xlim(128.0, 134.0)
    ax.set_ylim(16.0, 22.0)
    ax.set_xticks([128, 130, 132, 134])
    ax.set_xticklabels(["128°E", "130°E", "132°E", "134°E"], fontsize=8.5)
    ax.set_yticks([16, 18, 20, 22])
    if idx == 0:
        ax.set_yticklabels(["16°N", "18°N", "20°N", "22°N"], fontsize=8.5)
        ax.set_ylabel("Latitude", fontsize=9.5, labelpad=4)
    ax.set_xlabel("Longitude", fontsize=9.5, labelpad=4)
    ax.set_title(f"$z = {int(round(depth_m))}$ m", fontsize=9.5, pad=5)

cax = fig.add_axes([0.90, 0.19, 0.018, 0.68])
cb = fig.colorbar(im, cax=cax, orientation="vertical")
cb.set_ticks([-6, -4, -2, 0, 2, 4, 6])
cb.ax.tick_params(labelsize=8.5, direction="out", width=0.75, length=3.0)
cb.set_label("Sound speed anomaly (m/s)", fontsize=9.5, labelpad=5)
cb.outline.set_edgecolor("#000000")
cb.outline.set_linewidth(0.8)

out_path = os.path.join(BASE_DIR, "input_depth_slices.png")
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
