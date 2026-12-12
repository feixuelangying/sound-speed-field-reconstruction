import csv
import json
import os
import numpy as np
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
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
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

with open(os.path.join(BASE_DIR, "conformal_scores.csv"), "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    scores = np.array([float(row["s"]) for row in reader], dtype=float)

with open(os.path.join(BASE_DIR, "conformal_params.json"), "r", encoding="utf-8") as f:
    params = json.load(f)

k_val = float(params["k_coverage_factor"])
bw_method = float(params["bw_method"])
s_max = float(params["s_max_plot"])

kde = gaussian_kde(scores, bw_method=bw_method)
xg = np.linspace(0.0, s_max, 300)
yg = kde(xg)

fig, ax = plt.subplots(figsize=(3.9, 2.75))
ax.set_axisbelow(True)
ax.grid(True, linestyle="--", linewidth=0.55, color="#D4D4D4")

m_lo = xg <= k_val
m_hi = xg >= k_val
ax.fill_between(xg[m_lo], 0.0, yg[m_lo], color="#7FB2E5", alpha=0.52, linewidth=0, zorder=2)
ax.fill_between(xg[m_hi], 0.0, yg[m_hi], color="#E57373", alpha=0.72, linewidth=0, zorder=2)
ax.plot(xg, yg, color="#1F5AA6", linewidth=1.6, zorder=3)
ax.axvline(k_val, color="#C82423", linewidth=1.35, linestyle="--", zorder=4)

ymax = float(yg.max()) * 1.18
ax.set_xlim(0.0, s_max)
ax.set_ylim(0.0, ymax)
ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
ax.tick_params(labelsize=8.5)
ax.set_xlabel("Nonconformity score $s$", fontsize=9.5, labelpad=4)
ax.set_ylabel("Probability density", fontsize=9.5, labelpad=5)

ax.text(
    k_val - 0.07,
    ymax * 0.90,
    f"$k = {k_val:.4f}$",
    color="#C82423",
    fontsize=8.5,
    fontweight="bold",
    ha="right",
    va="center",
)

handles = [
    Line2D([0], [0], color="#1F5AA6", lw=1.6, label="Score density"),
    Patch(facecolor="#7FB2E5", alpha=0.52, edgecolor="none", label="$s \\leq k$"),
    Patch(facecolor="#E57373", alpha=0.72, edgecolor="none", label="$s > k$"),
    Line2D([0], [0], color="#C82423", lw=1.35, ls="--", label="Threshold $k$"),
]
leg = ax.legend(
    handles=handles,
    loc="upper right",
    bbox_to_anchor=(0.985, 0.96),
    frameon=True,
    facecolor="#FFFFFF",
    edgecolor="#333333",
    framealpha=1.0,
    fancybox=False,
    fontsize=7.6,
    handlelength=1.4,
    handletextpad=0.5,
    borderpad=0.42,
    labelspacing=0.32,
)
leg.get_frame().set_linewidth(0.65)
leg.set_zorder(6)

out_path = os.path.join(BASE_DIR, "conformal_distribution.png")
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
