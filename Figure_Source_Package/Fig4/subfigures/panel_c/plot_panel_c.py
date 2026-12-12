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

bands = []
labels = []
rmse_emp = []
ur_single = []
ur_ml = []
ur_mom = []
with open(os.path.join(BASE_DIR, "band_ur_rmse.csv"), "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        bands.append(int(row["band"]))
        labels.append(row["depth_band"])
        rmse_emp.append(float(row["rmse"]))
        ur_single.append(float(row["u_r_single"]))
        ur_ml.append(float(row["u_r_ml"]))
        ur_mom.append(float(row["u_r_moment"]))

ys = np.array(bands, dtype=float)
c_blue = "#1F5AA6"
c_blue_fill = "#5B9BD5"
c_blue_edge = "#1F4E79"
c_red = "#C82423"
c_red_fill = "#D95F59"
c_red_edge = "#8E1B1A"
c_neu_fill = "#D9E0E8"
c_neu_edge = "#66707A"

fig, ax = plt.subplots(figsize=(4.4, 3.3), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
ax.set_facecolor("#FFFFFF")
ax.set_axisbelow(True)

ax.set_xlim(0.0, 3.60)
ax.set_ylim(5.55, -2.05)
ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
ax.set_yticks(bands)
ax.set_yticklabels(labels)
ax.tick_params(axis="both", which="major", length=3.5, width=0.75, labelsize=9.0)
ax.grid(True, which="major", linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4")

ax.barh(ys, rmse_emp, height=0.50, facecolor=c_neu_fill, edgecolor=c_neu_edge, linewidth=0.75, zorder=2.0)

ax.plot(
    ur_single, ys, color="#000000", lw=1.35, ls=(0, (3.6, 1.8)),
    marker="o", markersize=5.0, markerfacecolor="#FFFFFF",
    markeredgecolor="#000000", markeredgewidth=0.95, zorder=3.2,
)
ax.plot(
    ur_ml, ys, color=c_blue, lw=1.55,
    marker="s", markersize=5.2, markerfacecolor=c_blue_fill,
    markeredgecolor=c_blue_edge, markeredgewidth=0.90, zorder=4.0,
)
ax.plot(
    ur_mom, ys, color=c_red, lw=1.75,
    marker="o", markersize=5.6, markerfacecolor=c_red_fill,
    markeredgecolor=c_red_edge, markeredgewidth=0.95, zorder=4.8,
)

handles = [
    Patch(facecolor=c_neu_fill, edgecolor=c_neu_edge, linewidth=0.75, label="Empirical RMSE"),
    Line2D([0], [0], color=c_blue, lw=1.4, marker="s", markersize=5.0,
           markerfacecolor=c_blue_fill, markeredgecolor=c_blue_edge, markeredgewidth=0.85,
           label=r"ML-banded $u_{\mathrm{r}}$"),
    Line2D([0], [0], color="#000000", lw=1.25, ls=(0, (3.6, 1.8)), marker="o", markersize=4.8,
           markerfacecolor="#FFFFFF", markeredgecolor="#000000", markeredgewidth=0.9,
           label=r"Single kernel $u_{\mathrm{r}}$"),
    Line2D([0], [0], color=c_red, lw=1.55, marker="o", markersize=5.2,
           markerfacecolor=c_red_fill, markeredgecolor=c_red_edge, markeredgewidth=0.9,
           label=r"Moment-anchored $u_{\mathrm{r}}$"),
]
leg = ax.legend(
    handles=handles, loc="upper center", ncol=2, frameon=True, fancybox=False,
    edgecolor="#333333", facecolor="#FFFFFF", framealpha=1.0,
    fontsize=7.7, borderpad=0.45, labelspacing=0.4, columnspacing=1.3, handlelength=2.1,
)
leg.get_frame().set_linewidth(0.75)

ax.set_xlabel(r"GP std. $u_{\mathrm{r}}$ / empirical RMSE (m/s)", fontsize=10.0, labelpad=4.0)
ax.set_ylabel("Depth band (m)", fontsize=10.0, labelpad=4.0)

fig.tight_layout()
fig.savefig(os.path.join(BASE_DIR, "panel_c.png"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
