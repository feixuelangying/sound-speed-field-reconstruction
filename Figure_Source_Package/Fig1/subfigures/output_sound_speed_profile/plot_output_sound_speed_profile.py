import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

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

z_list, r_list, hw1_list, hwk_list = [], [], [], []
with open(os.path.join(BASE_DIR, "output_profile.csv"), "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        z_list.append(float(row["depth_m"]))
        r_list.append(float(row["residual_hat_ms"]))
        hw1_list.append(float(row["half_width_1sigma_ms"]))
        hwk_list.append(float(row["half_width_k_ms"]))

z_r = np.array(z_list, dtype=float)
rh = np.array(r_list, dtype=float)
hw_1 = np.array(hw1_list, dtype=float)
hw_k = np.array(hwk_list, dtype=float)

fig, ax = plt.subplots(figsize=(3.3, 3.6))
ax.set_axisbelow(True)
ax.grid(True, linestyle="--", linewidth=0.55, color="#D4D4D4")

ax.axvline(0.0, color="#666666", linewidth=0.85, linestyle="--", zorder=1)
ax.fill_betweenx(z_r, rh - hw_k, rh + hw_k, color="#E57373", alpha=0.26, linewidth=0, zorder=2)
ax.fill_betweenx(z_r, rh - hw_1, rh + hw_1, color="#E57373", alpha=0.38, linewidth=0, zorder=2.5)
ax.plot(rh - hw_k, z_r, color="#C82423", linewidth=0.65, alpha=0.75, zorder=3)
ax.plot(rh + hw_k, z_r, color="#C82423", linewidth=0.65, alpha=0.75, zorder=3)
ax.plot(rh, z_r, color="#B81D1C", linewidth=1.6, zorder=4)

ax.set_xlim(-10.2, 6.2)
ax.set_ylim(1800.0, 0.0)
ax.set_xticks([-10, -8, -6, -4, -2, 0, 2, 4, 6])
ax.set_yticks([0, 300, 600, 900, 1200, 1500, 1800])
ax.tick_params(labelsize=8.5)
ax.set_xlabel("Residual $\\hat{r}(z)$ (m/s)", fontsize=9.5, labelpad=4)
ax.set_ylabel("Depth $z$ (m)", fontsize=9.5, labelpad=4)

handles = [
    Line2D([0], [0], color="#B81D1C", lw=1.6, label="$\\hat{r}(z)$"),
    Patch(facecolor="#E57373", alpha=0.55, edgecolor="none", label="$\\pm u_{\\mathrm{c}}$"),
    Patch(facecolor="#E57373", alpha=0.26, edgecolor="#C82423", lw=0.65, label="$\\pm k u_{\\mathrm{c}}$"),
]
leg = ax.legend(
    handles=handles,
    loc="lower left",
    frameon=True,
    facecolor="#FFFFFF",
    edgecolor="#333333",
    framealpha=1.0,
    fancybox=False,
    fontsize=8.2,
    handlelength=1.8,
    borderpad=0.45,
    labelspacing=0.35,
)
leg.get_frame().set_linewidth(0.65)

out_path = os.path.join(BASE_DIR, "output_sound_speed_profile.png")
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
