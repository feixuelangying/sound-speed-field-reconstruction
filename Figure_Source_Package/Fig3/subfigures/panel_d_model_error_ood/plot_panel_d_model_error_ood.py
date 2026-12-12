import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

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
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

C_BLUE = "#1F5AA6"
C_RED = "#C82423"
C_RED_FILL = "#E57373"
C_TEAL = "#167D6B"

band_labels = []
um_min, um_max, um_mean, um_cells = [], [], [], []
s_min, s_max, s_mean = [], [], []
r_west, r_east, r_mean, r_min, r_max = [], [], [], [], []

with open(os.path.join(BASE_DIR, "model_error_ood_by_band.csv"), "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        band_labels.append(r["band_label"])
        um_min.append(float(r["um_min_ms"]))
        um_max.append(float(r["um_max_ms"]))
        um_mean.append(float(r["um_mean_ms"]))
        um_cells.append([float(r["um_s0_ms"]), float(r["um_s1_ms"]), float(r["um_s2_ms"]), float(r["um_s3_ms"])])
        s_min.append(float(r["loo_season_min_ms"]))
        s_max.append(float(r["loo_season_max_ms"]))
        s_mean.append(float(r["loo_season_mean_ms"]))
        r_west.append(float(r["loo_region_west_ms"]))
        r_east.append(float(r["loo_region_east_ms"]))
        r_mean.append(float(r["loo_region_mean_ms"]))
        r_min.append(float(r["loo_region_min_ms"]))
        r_max.append(float(r["loo_region_max_ms"]))

with open(os.path.join(BASE_DIR, "model_error_summary.json"), "r", encoding="utf-8") as f:
    summary = json.load(f)

um_overall = float(summary["um_overall_mean_ms"])
ys = np.arange(len(band_labels), dtype=float)
dy_in, dy_s, dy_r = -0.20, 0.02, 0.24

fig, ax = plt.subplots(figsize=(4.6, 3.65))
ax.set_axisbelow(True)
ax.grid(True, which="major", linestyle="--", linewidth=0.55, color="#D4D4D4")

ax.axvline(um_overall, color=C_BLUE, linewidth=1.0, linestyle=(0, (4.0, 2.6)), alpha=0.80, zorder=1.8)

ax.fill_betweenx(
    ys + dy_r,
    np.array(r_min),
    np.array(r_max),
    facecolor=to_rgba(C_RED_FILL, 0.16),
    edgecolor="none",
    zorder=2,
)
for y, x0, x1 in zip(ys, r_min, r_max):
    ax.plot([x0, x1], [y + dy_r, y + dy_r], color=C_RED, linewidth=1.45, zorder=3.2)
ax.plot(r_mean, ys + dy_r, color=C_RED, linewidth=1.0, linestyle=(0, (2.2, 1.8)), zorder=3.4)
ax.scatter(r_west, ys + dy_r, marker="^", s=30, facecolor=C_RED, edgecolor=C_RED, linewidths=0.75, zorder=4.2)
ax.scatter(r_east, ys + dy_r, marker="^", s=28, facecolor="#FFFFFF", edgecolor=C_RED, linewidths=0.95, zorder=4.1)

for y, x0, x1 in zip(ys, s_min, s_max):
    ax.plot([x0, x1], [y + dy_s, y + dy_s], color=C_TEAL, linewidth=1.25, zorder=3.6)
    ax.plot([x0, x0], [y + dy_s - 0.06, y + dy_s + 0.06], color=C_TEAL, linewidth=0.9, zorder=3.6)
    ax.plot([x1, x1], [y + dy_s - 0.06, y + dy_s + 0.06], color=C_TEAL, linewidth=0.9, zorder=3.6)
ax.plot(s_mean, ys + dy_s, color=C_TEAL, linewidth=1.2, linestyle=(0, (4.0, 1.8)), zorder=3.8)
ax.scatter(s_mean, ys + dy_s, marker="D", s=24, facecolor="#FFFFFF", edgecolor=C_TEAL, linewidths=0.95, zorder=4.4)

for bi, (y, x0, x1) in enumerate(zip(ys, um_min, um_max)):
    ax.plot([x0, x1], [y + dy_in, y + dy_in], color=C_BLUE, linewidth=1.35, zorder=4.8)
    ax.plot([x0, x0], [y + dy_in - 0.07, y + dy_in + 0.07], color=C_BLUE, linewidth=0.95, zorder=4.8)
    ax.plot([x1, x1], [y + dy_in - 0.07, y + dy_in + 0.07], color=C_BLUE, linewidth=0.95, zorder=4.8)
    for cv in um_cells[bi]:
        ax.scatter([cv], [y + dy_in], s=10.0, facecolor="#FFFFFF", edgecolor=C_BLUE, linewidths=0.65, zorder=5.0)
ax.plot(um_mean, ys + dy_in, color=C_BLUE, linewidth=1.6, zorder=5.3)
ax.scatter(um_mean, ys + dy_in, marker="o", s=32, facecolor=C_BLUE, edgecolor="#FFFFFF", linewidths=0.85, zorder=5.6)

ax.set_xlim(0.0, 2.38)
ax.set_ylim(5.55, -0.55)
ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
ax.set_xticklabels(["0.0", "0.5", "1.0", "1.5", "2.0"], fontsize=8.8)
ax.set_xticks([0.25, 0.75, 1.25, 1.75, 2.25], minor=True)
ax.set_yticks(ys)
ax.set_yticklabels(band_labels, fontsize=8.8)
ax.set_xlabel("Model error $u_{\\mathrm{m}}$ (m/s)", fontsize=9.8, labelpad=4)
ax.set_ylabel("Depth band (m)", fontsize=9.8, labelpad=5)

handles = [
    Line2D([0], [0], color=C_BLUE, lw=1.4, marker="o", ms=5.0, mfc=C_BLUE, mec=C_BLUE, label="In-dist. $u_{\\mathrm{m}}$ (4 seasons)"),
    Line2D([0], [0], color=C_BLUE, lw=1.05, ls=(0, (3.5, 2.2)), label=f"In-dist. mean ({um_overall:.2f} m/s)"),
    Line2D([0], [0], color=C_TEAL, lw=1.2, ls=(0, (4.0, 1.8)), marker="D", ms=4.5, mfc="#FFFFFF", mec=C_TEAL, mew=0.9, label="LOO-season OOD"),
    Line2D([0], [0], color=C_RED, lw=1.35, marker="^", ms=5.2, mfc=C_RED, mec=C_RED, label="LOO-region (West)"),
    Line2D([0], [0], color=C_RED, lw=1.15, ls=(0, (2.2, 1.8)), marker="^", ms=5.0, mfc="#FFFFFF", mec=C_RED, mew=0.9, label="LOO-region (East)"),
]
leg = ax.legend(
    handles=handles,
    loc="upper right",
    frameon=True,
    facecolor="#FFFFFF",
    edgecolor="#333333",
    framealpha=1.0,
    fancybox=False,
    fontsize=7.4,
    handlelength=1.9,
    handletextpad=0.5,
    borderpad=0.42,
    labelspacing=0.33,
)
leg.get_frame().set_linewidth(0.65)
leg.set_zorder(8)

out_path = os.path.join(BASE_DIR, "panel_d_model_error_ood.png")
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
