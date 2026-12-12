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
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

xs, wrmses, is_adopted = [], [], []
base_wrmse = 0.0
with open(os.path.join(BASE_DIR, "feature_ablation.csv"), "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        xs.append(float(r["config_idx"]))
        wrmses.append(float(r["val_wrmse_ms"]))
        is_adopted.append(int(r["is_adopted"]))
        base_wrmse = float(r["baseline_wrmse_ms"])

xs = np.array(xs, dtype=float)
ylim = (1.60, 2.56)

fig, ax = plt.subplots(figsize=(4.6, 3.65))
ax.set_axisbelow(True)
ax.yaxis.grid(True, which="major", linestyle="--", linewidth=0.55, color="#D4D4D4")

for x, val, adopted in zip(xs, wrmses, is_adopted):
    fc, ec = ("#D95F59", "#8E1B1A") if adopted else ("#5B9BD5", "#1F4E79")
    ax.bar(x, val - ylim[0], bottom=ylim[0], width=0.52, facecolor=fc, edgecolor=ec, linewidth=0.9, zorder=3)
    ax.text(
        x,
        val + 0.025,
        f"{val:.2f}",
        fontsize=8.6,
        fontweight="bold" if adopted else "normal",
        color="#C82423" if adopted else "#000000",
        ha="center",
        va="bottom",
        zorder=5,
    )

ax.axhline(base_wrmse, color="#000000", linewidth=1.15, linestyle=(0, (4.5, 2.6)), alpha=0.92, zorder=4)

ax.set_xlim(-0.65, 3.65)
ax.set_ylim(ylim)
ax.set_xticks([0, 1, 2, 3])
ax.set_xticklabels(["F0 ($x, y, z$)", "F1 (+season)", "F2 (+$c_{\\mathrm{b}}$)", "F3 (full 8D)"], fontsize=8.6)
ax.set_yticks([1.6, 1.8, 2.0, 2.2, 2.4])
ax.set_yticklabels(["1.6", "1.8", "2.0", "2.2", "2.4"], fontsize=8.8)
ax.set_yticks([1.7, 1.9, 2.1, 2.3, 2.5], minor=True)
ax.set_xlabel("Feature set configuration", fontsize=9.8, labelpad=4)
ax.set_ylabel("Validation WRMSE (m/s)", fontsize=9.8, labelpad=5)

handles = [
    Line2D([0], [0], color="#000000", lw=1.15, ls=(0, (4.0, 2.2)), label=f"Zero-mean baseline ({base_wrmse:.2f})"),
    Patch(facecolor="#5B9BD5", edgecolor="#1F4E79", lw=0.8, label="Ablated feature sets"),
    Patch(facecolor="#D95F59", edgecolor="#8E1B1A", lw=0.8, label="Adopted 8D features"),
]
leg = ax.legend(
    handles=handles,
    loc="upper right",
    bbox_to_anchor=(0.98, 0.80),
    frameon=True,
    facecolor="#FFFFFF",
    edgecolor="#333333",
    framealpha=1.0,
    fancybox=False,
    fontsize=7.8,
    handlelength=1.9,
    borderpad=0.45,
    labelspacing=0.38,
)
leg.get_frame().set_linewidth(0.65)

out_path = os.path.join(BASE_DIR, "panel_b_feature_ablation.png")
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
