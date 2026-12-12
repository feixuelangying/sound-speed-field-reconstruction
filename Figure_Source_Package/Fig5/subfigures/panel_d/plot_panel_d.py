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
})

regimes = []
with open(os.path.join(BASE_DIR, "regime_metrics.csv"), "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        regimes.append({
            "id": row["id"],
            "label": row["label"],
            "cov_w": float(row["cov_w"]),
            "cov_pw": float(row["cov_pw"]),
            "rmse": float(row["rmse"]),
            "mpiw": float(row["mpiw"]),
            "winkler": float(row["winkler"]),
        })

c_blue_fill = "#5B9BD5"
c_blue_edge = "#1F4E79"
c_teal_fill = "#78C2B4"
c_teal = "#167D6B"
c_red_fill = "#D95F59"
c_red_edge = "#8E1B1A"

fig, ax = plt.subplots(figsize=(4.5, 3.55), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
ax.set_facecolor("#FFFFFF")
ax.set_axisbelow(True)

ax.set_xlim(-0.55, 2.55)
ax.set_ylim(0.0, 16.5)
ax.set_xticks([0, 1, 2])
ax.set_xticklabels([r["label"] for r in regimes])
ax.set_yticks([0, 3, 6, 9, 12, 15])
ax.tick_params(axis="both", which="major", length=3.5, width=0.75, labelsize=8.6)
ax.xaxis.grid(False)
ax.yaxis.grid(True, which="major", linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4")

metric_cfg = [
    ("rmse", -0.24, c_blue_fill, c_blue_edge),
    ("mpiw", 0.00, c_teal_fill, c_teal),
    ("winkler", 0.24, c_red_fill, c_red_edge),
]

for i, reg in enumerate(regimes):
    for key, dx, fc, ec in metric_cfg:
        val = reg[key]
        ax.bar(i + dx, val, width=0.22, facecolor=fc, edgecolor=ec, linewidth=0.8, zorder=3.0)
        ax.text(i + dx, val + 0.35, f"{val:.2f}", fontsize=7.7, color="#000000", ha="center", va="bottom", zorder=4.5)

    ax.text(
        i, 17.6, f"Cov$_\\mathrm{{w}}$ = {reg['cov_w']:.3f}",
        fontsize=7.6, fontweight="bold" if i == 0 else "normal",
        color="#000000", ha="center", va="bottom", clip_on=False,
    )
    ax.text(
        i, 16.75, f"(pw: {reg['cov_pw']:.3f})",
        fontsize=7.4, color="#000000", ha="center", va="bottom", clip_on=False,
    )

handles = [
    Patch(facecolor=c_blue_fill, edgecolor=c_blue_edge, linewidth=0.75, label="RMSE (m/s)"),
    Patch(facecolor=c_teal_fill, edgecolor=c_teal, linewidth=0.75, label="95% MPIW (m/s)"),
    Patch(facecolor=c_red_fill, edgecolor=c_red_edge, linewidth=0.75, label="Winkler score (m/s)"),
]
leg = ax.legend(
    handles=handles, loc="upper left", frameon=True, fancybox=False,
    edgecolor="#333333", facecolor="#FFFFFF", framealpha=1.0,
    fontsize=7.7, borderpad=0.45, labelspacing=0.4, handlelength=1.9,
)
leg.get_frame().set_linewidth(0.75)

ax.set_xlabel("Evaluation regime", fontsize=9.8, labelpad=4.0)
ax.set_ylabel("Metric value (m/s)", fontsize=9.8, labelpad=4.0)

fig.subplots_adjust(top=0.86)
fig.savefig(os.path.join(BASE_DIR, "panel_d.png"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
