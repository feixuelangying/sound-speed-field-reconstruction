import csv
import json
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
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.0,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

with open(os.path.join(BASE_DIR, "split_totals.json"), "r", encoding="utf-8") as f:
    totals = json.load(f)

rows = []
with open(os.path.join(BASE_DIR, "scene_counts_by_block.csv"), "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        rows.append((
            int(r["row_idx"]),
            r["block_label"],
            int(r["n_train"]),
            int(r["n_calib"]),
            int(r["n_test"]),
        ))

n_b = len(rows)
n_east = int(totals["n_east_blocks"])

fig, ax = plt.subplots(figsize=(2.85, 3.65))
ax.set_axisbelow(True)
ax.xaxis.grid(True, linestyle="--", linewidth=0.55, color="#D4D4D4")

bh = 0.66
for bi, _, nt, nc, nte in rows:
    yc = float(n_b - 1 - bi) + 0.5
    if nt > 0:
        ax.barh(yc, nt, left=0, height=bh, color="#5B9BD5", edgecolor="#1F4E79", linewidth=0.55, zorder=3)
    if nc > 0:
        ax.barh(yc, nc, left=nt, height=bh, color="#F2AE66", edgecolor="#D96B08", linewidth=0.55, zorder=3)
    if nte > 0:
        ax.barh(yc, nte, left=nt + nc, height=bh, color="#D95F59", edgecolor="#8E1B1A", linewidth=0.55, zorder=3)

y_div = float(n_b - n_east)
ax.axhline(y_div, color="#000000", linewidth=0.95, linestyle=(0, (4.0, 2.4)), zorder=4)

ax.set_xlim(0.0, 72.0)
ax.set_ylim(0.0, float(n_b))
ax.set_xticks([0, 30, 60])
ax.set_xticklabels(["0", "30", "60"], fontsize=8.8)

yticks = [float(n_b - 1 - bi) + 0.5 for bi, _, _, _, _ in rows]
ylabels = [lbl for _, lbl, _, _, _ in rows]
ax.set_yticks(yticks)
ax.set_yticklabels(ylabels, fontsize=7.4)

ax.set_xlabel("Scenes", fontsize=9.8, labelpad=4)
ax.set_ylabel("6° spatial block (East / West)", fontsize=9.8, labelpad=5)

handles = [
    Patch(facecolor="#5B9BD5", edgecolor="#1F4E79", linewidth=0.65, label=f"Train ({totals['n_train']})"),
    Patch(facecolor="#F2AE66", edgecolor="#D96B08", linewidth=0.65, label=f"Calib ({totals['n_calib']})"),
    Patch(facecolor="#D95F59", edgecolor="#8E1B1A", linewidth=0.65, label=f"Test ({totals['n_test']})"),
]
leg = ax.legend(
    handles=handles,
    loc="lower right",
    frameon=True,
    facecolor="#FFFFFF",
    edgecolor="#333333",
    framealpha=1.0,
    fancybox=False,
    fontsize=7.4,
    handlelength=1.2,
    borderpad=0.4,
    labelspacing=0.32,
)
leg.get_frame().set_linewidth(0.65)

out_path = os.path.join(BASE_DIR, "panel_b2_scene_counts.png")
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
