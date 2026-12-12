import csv
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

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

with open(os.path.join(BASE_DIR, "split_meta.json"), "r", encoding="utf-8") as f:
    meta = json.load(f)

block_labels = []
with open(os.path.join(BASE_DIR, "blocks_meta.csv"), "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        block_labels.append(r["block_label"])

roles = []
with open(os.path.join(BASE_DIR, "chessboard_roles.csv"), "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        roles.append((int(r["row_idx"]), int(r["col_idx"]), r["role"]))

anchored = []
with open(os.path.join(BASE_DIR, "anchored_cells.csv"), "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        anchored.append((int(r["row_idx"]), int(r["col_idx"])))

n_t = int(meta["n_t"])
n_b = int(meta["n_b"])
n_east = int(meta["n_east_blocks"])

role_colors = {
    "train": "#5B9BD5",
    "calib": "#F2AE66",
    "test": "#D95F59",
    "empty": "#F2F4F7",
}

fig, ax = plt.subplots(figsize=(4.85, 3.65))
gx, gy = 0.14, 0.18
for bi, ti, role in roles:
    y0 = (n_b - 1 - bi) + gy / 2.0
    ax.add_patch(
        Rectangle(
            (ti + gx / 2.0, y0),
            1.0 - gx,
            1.0 - gy,
            facecolor=role_colors[role],
            edgecolor="none",
            zorder=2,
        )
    )

y_div = float(n_b - n_east)
ax.axhline(y_div, color="#000000", linewidth=1.05, linestyle=(0, (4.5, 2.5)), zorder=4)

for bi, ti in anchored:
    y0 = float(n_b - 1 - bi)
    ax.add_patch(
        Rectangle((float(ti), y0), 1.0, 1.0, facecolor="none", edgecolor="#000000", linewidth=1.15, zorder=5)
    )

ax.set_xlim(0.0, float(n_t))
ax.set_ylim(0.0, float(n_b))

xticks = [float(item["col_idx"]) for item in meta["year_ticks"]]
xticklabels = [str(item["year"]) for item in meta["year_ticks"]]
ax.set_xticks(xticks)
ax.set_xticklabels(xticklabels, fontsize=8.8)

yticks = [float(n_b - 1 - bi) + 0.5 for bi in range(n_b)]
ax.set_yticks(yticks)
ax.set_yticklabels(block_labels, fontsize=7.4)

ax.set_xlabel("Year (monthly scenes)", fontsize=9.8, labelpad=4)
ax.set_ylabel("6° spatial block (East / West)", fontsize=9.8, labelpad=5)

handles = [
    Patch(facecolor="#5B9BD5", edgecolor="#1F4E79", linewidth=0.7, label=f"Train ({meta['n_train']})"),
    Patch(facecolor="#F2AE66", edgecolor="#D96B08", linewidth=0.7, label=f"Calib ({meta['n_calib']})"),
    Patch(facecolor="#D95F59", edgecolor="#8E1B1A", linewidth=0.7, label=f"Test ({meta['n_test']})"),
    Patch(facecolor="#F2F4F7", edgecolor="#888888", linewidth=0.7, label="Empty"),
]
leg = ax.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.025),
    ncol=4,
    frameon=True,
    facecolor="#FFFFFF",
    edgecolor="#333333",
    framealpha=1.0,
    fancybox=False,
    fontsize=7.6,
    handlelength=1.15,
    columnspacing=1.0,
    handletextpad=0.45,
    borderpad=0.4,
)
leg.get_frame().set_linewidth(0.65)

out_path = os.path.join(BASE_DIR, "panel_b1_chessboard.png")
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
