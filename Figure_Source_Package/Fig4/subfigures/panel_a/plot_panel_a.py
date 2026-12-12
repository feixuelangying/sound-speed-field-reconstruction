import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.interpolate import PchipInterpolator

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

rows = []
with open(os.path.join(BASE_DIR, "nll_scan.csv"), "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        rows.append((float(row["sigma2"]), float(row["nll_1e4"]), row["tag"]))

xs = np.array([r[0] for r in rows], dtype=float)
ys = np.array([r[1] for r in rows], dtype=float)
pchip = PchipInterpolator(xs, ys)
x_dense = np.linspace(xs[0], xs[-1], 400)
y_dense = pchip(x_dense)

s2_mom, nll_mom = [(r[0], r[1]) for r in rows if r[2] == "moment"][0]
s2_ml, nll_ml = [(r[0], r[1]) for r in rows if r[2] == "ml_fit"][0]

c_blue = "#1F5AA6"
c_blue_fill = "#5B9BD5"
c_blue_edge = "#1F4E79"
c_red = "#C82423"
c_red_fill = "#D95F59"
c_red_edge = "#8E1B1A"

fig, ax = plt.subplots(figsize=(4.4, 3.3), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
ax.set_facecolor("#FFFFFF")
ax.set_axisbelow(True)

ax.set_xlim(0.0, 42.5)
ax.set_ylim(2.5, 9.6)
ax.set_xticks([0, 10, 20, 30, 40])
ax.set_xticks([5, 15, 25, 35], minor=True)
ax.set_yticks([3, 4, 5, 6, 7, 8, 9])
ax.tick_params(axis="both", which="major", length=3.5, width=0.75, labelsize=9.0)
ax.tick_params(axis="both", which="minor", length=2.0, width=0.6, labelsize=0)
ax.grid(True, which="major", linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4")

ax.plot([s2_mom, s2_mom], [2.5, nll_mom], color=c_red, lw=1.1, ls="--", zorder=2.5)
ax.plot([s2_ml, s2_ml], [2.5, nll_ml], color=c_blue, lw=1.1, ls="--", zorder=2.5)
ax.plot(x_dense, y_dense, color=c_blue, lw=1.8, solid_capstyle="round", zorder=3.5)

for s2_v, nll_v, tag in rows:
    if tag == "scan" and abs(s2_v - 2.5) > 0.05:
        ax.scatter(
            [s2_v], [nll_v], s=30, marker="o",
            facecolor="#FFFFFF", edgecolor=c_blue, linewidths=1.1, zorder=4.2,
        )

ax.scatter(
    [s2_mom], [nll_mom], s=58, marker="o",
    facecolor=c_red_fill, edgecolor=c_red_edge, linewidths=1.1, zorder=5.0,
)
ax.scatter(
    [s2_ml], [nll_ml], s=52, marker="D",
    facecolor=c_blue_fill, edgecolor=c_blue_edge, linewidths=1.1, zorder=5.0,
)

ax.text(
    s2_mom + 1.2, nll_mom - 0.05, r"$\sigma^2 = 2.484$",
    fontsize=8.5, fontweight="bold", color=c_red, va="center", ha="left", zorder=6.0,
)
ax.text(
    s2_ml + 1.1, nll_ml + 0.32, r"$\sigma^2 = 10.12$",
    fontsize=8.5, fontweight="bold", color=c_blue, va="bottom", ha="left", zorder=6.0,
)

ax.annotate(
    "", xy=(s2_ml, 3.05), xytext=(s2_mom, 3.05),
    arrowprops=dict(arrowstyle="<|-|>", color="#000000", lw=0.95, mutation_scale=8.5),
    zorder=5.5,
)
ax.text(
    (s2_mom + s2_ml) / 2.0, 3.20, "4.1\u00d7",
    fontsize=8.5, fontweight="bold", color="#000000", ha="center", va="bottom", zorder=6.0,
)

handles = [
    Line2D([0], [0], color=c_blue, lw=1.4, marker="o", markersize=5.2,
           markerfacecolor="#FFFFFF", markeredgecolor=c_blue, markeredgewidth=1.0,
           label="Marginal likelihood scan"),
    Line2D([0], [0], color="none", marker="o", markersize=6.0,
           markerfacecolor=c_red_fill, markeredgecolor=c_red_edge, markeredgewidth=1.0,
           label=r"Moment anchor ($\sigma^2 = 2.484$)"),
    Line2D([0], [0], color="none", marker="D", markersize=5.6,
           markerfacecolor=c_blue_fill, markeredgecolor=c_blue_edge, markeredgewidth=1.0,
           label=r"Type-II ML fit ($\sigma^2 = 10.12$)"),
]
leg = ax.legend(
    handles=handles, loc="upper right", frameon=True, fancybox=False,
    edgecolor="#333333", facecolor="#FFFFFF", framealpha=1.0,
    fontsize=7.8, borderpad=0.5, labelspacing=0.45, handlelength=2.1,
)
leg.get_frame().set_linewidth(0.75)

ax.set_xlabel(r"Prior variance $\sigma^2$ (m$^2$/s$^2$)", fontsize=10.0, labelpad=4.0)
ax.set_ylabel(r"Negative log marginal likelihood ($\times 10^4$)", fontsize=10.0, labelpad=4.0)

fig.tight_layout()
fig.savefig(os.path.join(BASE_DIR, "panel_a.png"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
