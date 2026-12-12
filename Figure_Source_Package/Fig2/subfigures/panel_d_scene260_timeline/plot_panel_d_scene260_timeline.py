import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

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

C_BLUE_FILL = "#5B9BD5"
C_BLUE_EDGE = "#1F4E79"
C_RED_FILL = "#D95F59"
C_RED_EDGE = "#8E1B1A"
C_TEAL = "#167D6B"
C_TEAL_FILL = "#78C2B4"

day_a, day_b, day_c = [], [], []
with open(os.path.join(BASE_DIR, "scene260_timeline.csv"), "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        val = float(r["day"])
        if r["stream"] == "input_a":
            day_a.append(val)
        elif r["stream"] == "ref_b":
            day_b.append(val)
        elif r["stream"] == "ctd":
            day_c.append(val)

day_a = np.array(day_a, dtype=float)
day_b = np.array(day_b, dtype=float)
day_c = np.array(day_c, dtype=float)

fig, ax = plt.subplots(figsize=(5.1, 3.5))
ax.set_axisbelow(True)
ax.xaxis.grid(True, linestyle="--", linewidth=0.55, color="#D4D4D4")

ax.add_patch(
    Rectangle(
        (float(day_c.min()) - 0.35, -0.32),
        float(day_c.max() - day_c.min()) + 0.70,
        0.64,
        facecolor=C_TEAL_FILL,
        alpha=0.22,
        edgecolor=C_TEAL,
        linewidth=0.75,
        linestyle="--",
        zorder=1.5,
    )
)

for yt in (0.0, 1.0, 2.0):
    ax.axhline(yt, color="#888888", linewidth=0.75, zorder=2.0)

ax.vlines(day_a, 2.0 - 0.22, 2.0 + 0.22, color=C_BLUE_EDGE, linewidth=0.85, alpha=0.68, zorder=3)
ax.scatter(day_a, np.full_like(day_a, 2.0), s=36.0, marker="o", facecolor=C_BLUE_FILL, edgecolor=C_BLUE_EDGE, linewidth=0.8, zorder=4)

ax.vlines(day_b, 1.0 - 0.22, 1.0 + 0.22, color=C_RED_EDGE, linewidth=0.85, alpha=0.68, zorder=3)
ax.scatter(day_b, np.full_like(day_b, 1.0), s=34.0, marker="s", facecolor=C_RED_FILL, edgecolor=C_RED_EDGE, linewidth=0.8, zorder=4)

ax.vlines(day_c, -0.22, 0.22, color=C_TEAL, linewidth=0.75, alpha=0.65, zorder=3)
ax.scatter(day_c, np.full_like(day_c, 0.0), s=30.0, marker="^", facecolor=C_TEAL_FILL, edgecolor="#000000", linewidth=0.65, zorder=4)

ax.text(1.2, 0.46, "5-day CTD cruise (Aug 1–5)", color=C_TEAL, fontsize=8.2, ha="left", va="center", zorder=5)

ax.set_xlim(0.0, 32.0)
ax.set_ylim(-0.65, 2.75)
ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
ax.set_xticklabels(["1", "5", "10", "15", "20", "25", "30"], fontsize=8.8)
ax.set_yticks([0.0, 1.0, 2.0])
ax.set_yticklabels([f"CTD ({len(day_c)})", f"Ref. B ({len(day_b)})", f"Input A ({len(day_a)})"], fontsize=8.8)
ax.set_xlabel("Day of August 2021", fontsize=9.8, labelpad=4)
ax.set_ylabel("Observation stream", fontsize=9.8, labelpad=6)

handles = [
    Line2D([0], [0], marker="o", linestyle="none", markersize=6.0, markerfacecolor=C_BLUE_FILL, markeredgecolor=C_BLUE_EDGE, markeredgewidth=0.8, label=f"Input A cast ({len(day_a)})"),
    Line2D([0], [0], marker="s", linestyle="none", markersize=5.6, markerfacecolor=C_RED_FILL, markeredgecolor=C_RED_EDGE, markeredgewidth=0.8, label=f"Ref. B cast ({len(day_b)})"),
    Line2D([0], [0], marker="^", linestyle="none", markersize=6.0, markerfacecolor=C_TEAL_FILL, markeredgecolor="#000000", markeredgewidth=0.65, label=f"CTD station ({len(day_c)})"),
]
leg = ax.legend(
    handles=handles,
    loc="lower right",
    frameon=True,
    facecolor="#FFFFFF",
    edgecolor="#333333",
    framealpha=1.0,
    fancybox=False,
    fontsize=8.0,
    handletextpad=0.5,
    borderpad=0.45,
    labelspacing=0.35,
)
leg.get_frame().set_linewidth(0.65)

out_path = os.path.join(BASE_DIR, "panel_d_scene260_timeline.png")
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
