import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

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
    "text.color": "#000000",
})

season_vals = {0: [], 1: [], 2: [], 3: []}
with open(os.path.join(BASE_DIR, "scene_coverage_seasonal.csv"), "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        season_vals[int(row["season"])].append(float(row["cov_pw"]))

season_meta = []
with open(os.path.join(BASE_DIR, "season_aggregate.csv"), "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        season_meta.append({
            "season": int(row["season"]),
            "name": row["season_name"],
            "count": int(row["count"]),
            "agg_cov": float(row["agg_cov"]),
        })
season_meta.sort(key=lambda d: d["season"])

c_blue_fill = "#5B9BD5"
c_blue_edge = "#1F4E79"
c_teal_fill = "#78C2B4"
c_teal = "#167D6B"
c_orange_fill = "#F2AE66"
c_orange = "#D96B08"
c_red_fill = "#D95F59"
c_red_edge = "#8E1B1A"

season_cols = [
    (c_blue_fill, c_blue_edge),
    (c_teal_fill, c_teal),
    (c_orange_fill, c_orange),
    (c_red_fill, c_red_edge),
]

fig, ax = plt.subplots(figsize=(4.6, 3.35), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
ax.set_facecolor("#FFFFFF")
ax.set_axisbelow(True)

ax.set_xlim(0.830, 1.005)
ax.set_ylim(-0.60, 4.65)
ax.set_xticks([0.84, 0.88, 0.92, 0.96, 1.00])
ax.set_xticklabels(["0.84", "0.88", "0.92", "0.96", "1.00"])
ax.set_xticks([0.86, 0.90, 0.94, 0.98], minor=True)
ax.set_yticks([3.0, 2.0, 1.0, 0.0])
ax.set_yticklabels([f"{m['name']} ({m['count']})" for m in season_meta])
ax.tick_params(axis="both", which="major", length=3.5, width=0.75, labelsize=8.8)
ax.tick_params(axis="x", which="minor", length=2.0, width=0.6, labelsize=0)
ax.xaxis.grid(True, which="major", linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4")
ax.yaxis.grid(False)

ax.plot([0.950, 0.950], [-0.60, 3.45], color="#000000", lw=1.1, ls=(0, (4.5, 3)), zorder=2.2)

rng = np.random.default_rng(2026)
for meta in season_meta:
    s_idx = meta["season"]
    y_row = float(3 - s_idx)
    fc, ec = season_cols[s_idx]
    vals = np.array(season_vals[s_idx], dtype=float)
    q25, med, q75 = np.percentile(vals, [25, 50, 75])
    w_lo, w_hi = np.percentile(vals, [5, 95])

    ax.plot([w_lo, w_hi], [y_row, y_row], color="#333333", lw=1.05, zorder=2.5)
    ax.plot([w_lo, w_lo], [y_row - 0.12, y_row + 0.12], color="#333333", lw=0.95, zorder=2.5)
    ax.plot([w_hi, w_hi], [y_row - 0.12, y_row + 0.12], color="#333333", lw=0.95, zorder=2.5)
    ax.barh(y_row, q75 - q25, left=q25, height=0.34, facecolor=fc, edgecolor=ec, linewidth=0.85, alpha=0.45, zorder=3.0)
    ax.plot([med, med], [y_row - 0.17, y_row + 0.17], color="#000000", lw=1.35, zorder=3.5)

    jitter = rng.uniform(-0.26, -0.07, size=len(vals))
    ax.scatter(vals, y_row + jitter, s=14.0, facecolor=fc, edgecolor=ec, linewidths=0.45, alpha=0.85, zorder=4.0)
    ax.scatter([meta["agg_cov"]], [y_row + 0.08], marker="D", s=44, facecolor=ec, edgecolor="#FFFFFF", linewidths=0.75, zorder=5.0)
    ax.text(0.836, y_row + 0.15, f"agg: {meta['agg_cov']:.3f}", fontsize=7.5, color="#000000", ha="left", va="center", zorder=5.5)

handles = [
    Patch(facecolor=c_blue_fill, edgecolor=c_blue_edge, linewidth=0.75, label="IQR box + median"),
    Line2D([0], [0], color="none", marker="D", markersize=5.2,
           markerfacecolor=c_blue_edge, markeredgecolor="#000000", markeredgewidth=0.7,
           label="Season aggregate"),
    Line2D([0], [0], color="none", marker="o", markersize=5.2,
           markerfacecolor=c_blue_fill, markeredgecolor=c_blue_edge, markeredgewidth=0.8,
           label="Individual scene"),
    Line2D([0], [0], color="#000000", lw=1.1, ls=(0, (4, 3)), label="Nominal 0.95"),
]
leg = ax.legend(
    handles=handles, loc="upper center", ncol=2, frameon=True, fancybox=False,
    edgecolor="#333333", facecolor="#FFFFFF", framealpha=1.0,
    fontsize=7.4, borderpad=0.4, labelspacing=0.35, columnspacing=1.2, handlelength=2.0,
)
leg.get_frame().set_linewidth(0.75)

ax.set_xlabel("Per-scene empirical coverage", fontsize=9.8, labelpad=4.0)
ax.set_ylabel("Season (scene count)", fontsize=9.8, labelpad=4.0)

fig.tight_layout()
fig.savefig(os.path.join(BASE_DIR, "panel_c.png"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
