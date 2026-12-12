import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    "text.color": "#000000",
    "hatch.linewidth": 0.65,
})

rows = []
with open(os.path.join(BASE_DIR, "winkler_decomposition.csv"), "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        rows.append({
            "method": row["method"],
            "short": row["short_name"],
            "width_mean": float(row["width_mean"]),
            "penalty": float(row["penalty"]),
            "winkler": float(row["winkler"]),
        })

c_blue_fill = "#5B9BD5"
c_blue_pale = "#DCEAF7"
c_blue_edge = "#1F4E79"
c_red_fill = "#D95F59"
c_red_pale = "#F6D0CE"
c_red_edge = "#8E1B1A"
c_red_line = "#C82423"

n = len(rows)
ours_wk = [r["winkler"] for r in rows if r["method"] == "ours"][0]

fig, ax = plt.subplots(figsize=(3.65, 3.85), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
ax.set_facecolor("#FFFFFF")
ax.set_axisbelow(True)

ax.set_xlim(0.0, 31.0)
ax.set_ylim(-0.65, 7.65)
ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
ax.set_yticks([float(n - 1 - i) for i in range(n)])
ax.set_yticklabels([r["short"] for r in rows])
ax.tick_params(axis="both", which="major", length=3.5, width=0.75, labelsize=8.6)
ax.xaxis.grid(True, which="major", linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4")
ax.yaxis.grid(False)

ax.axvline(ours_wk, color=c_red_line, lw=1.05, ls=(0, (4.5, 3)), alpha=0.9, zorder=2.2)

bh = 0.54
for i, r in enumerate(rows):
    y = float(n - 1 - i)
    is_ours = r["method"] == "ours"
    fc_w = c_red_fill if is_ours else c_blue_fill
    fc_p = c_red_pale if is_ours else c_blue_pale
    ec = c_red_edge if is_ours else c_blue_edge
    lw = 0.9 if is_ours else 0.78

    ax.barh(y, r["width_mean"], height=bh, left=0.0, facecolor=fc_w, edgecolor=ec, linewidth=lw, zorder=3.0)
    ax.barh(y, r["penalty"], height=bh, left=r["width_mean"], facecolor=fc_p, edgecolor=ec, linewidth=lw, hatch="////", zorder=3.0)
    ax.text(
        r["winkler"] + 0.6, y, f"{r['winkler']:.2f}",
        fontsize=7.8, fontweight="bold" if is_ours else "normal",
        color=c_red_line if is_ours else "#000000", ha="left", va="center", zorder=5.0,
    )

handles = [
    Patch(facecolor=c_blue_fill, edgecolor=c_blue_edge, linewidth=0.75, label="Width"),
    Patch(facecolor=c_blue_pale, edgecolor=c_blue_edge, linewidth=0.75, hatch="////", label="Penalty"),
    Patch(facecolor=c_red_fill, edgecolor=c_red_edge, linewidth=0.75, label="Proposed"),
]
leg = ax.legend(
    handles=handles, loc="upper right", frameon=True, fancybox=False,
    edgecolor="#333333", facecolor="#FFFFFF", framealpha=1.0,
    fontsize=7.7, borderpad=0.45, labelspacing=0.4, handlelength=1.6,
)
leg.get_frame().set_linewidth(0.75)

ax.set_xlabel("Winkler score (m/s)", fontsize=9.6, labelpad=4.0)

fig.tight_layout()
fig.savefig(os.path.join(BASE_DIR, "panel_c.png"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
