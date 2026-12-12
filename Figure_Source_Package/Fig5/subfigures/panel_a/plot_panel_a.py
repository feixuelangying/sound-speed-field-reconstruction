import csv
import os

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
    "text.color": "#000000",
})

rows = []
with open(os.path.join(BASE_DIR, "k_candidates.csv"), "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        rows.append({
            "name": row["name"],
            "k": float(row["k"]),
            "cover_weighted": float(row["cover_weighted"]),
            "ci_lo": float(row["ci_lo"]),
            "ci_hi": float(row["ci_hi"]),
            "is_adopted": int(row["is_adopted"]),
        })

with open(os.path.join(BASE_DIR, "tolerance_band.csv"), "r", encoding="utf-8") as f:
    tol_row = next(csv.DictReader(f))
    tol_lo = float(tol_row["tol_lo"])
    tol_hi = float(tol_row["tol_hi"])
    nominal = float(tol_row["nominal"])

sub_map = {
    "k_calib": r"$k_{\mathrm{calib}}$",
    "k_pool": r"$k_{\mathrm{pool}}$",
    "k_calib_boot90": r"$k_{\mathrm{cal,b90}}$",
    "k_calib_boot95": r"$k_{\mathrm{cal,b95}}$",
    "k_pool_boot90": r"$k_{\mathrm{pool,b90}}$",
    "k_pool_boot95": r"$\mathbf{k}_{\mathbf{pool,b95}}$",
}

c_blue = "#1F5AA6"
c_blue_fill = "#5B9BD5"
c_blue_edge = "#1F4E79"
c_red = "#C82423"
c_red_fill = "#D95F59"
c_red_edge = "#8E1B1A"
c_teal = "#167D6B"
c_teal_fill = "#78C2B4"

fig, ax = plt.subplots(figsize=(4.6, 3.35), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
ax.set_facecolor("#FFFFFF")
ax.set_axisbelow(True)

ax.set_xlim(0.9375, 0.9615)
ax.set_ylim(-0.65, 7.15)
ax.set_xticks([0.940, 0.945, 0.950, 0.955, 0.960])
ax.set_xticklabels(["0.940", "0.945", "0.950", "0.955", "0.960"])
ax.set_xticks([0.9425, 0.9475, 0.9525, 0.9575], minor=True)

yticks = list(range(len(rows)))
ylabels = [f"{sub_map[r['name']]} ({r['k']:.3f})" for r in rows]
ax.set_yticks(yticks)
ax.set_yticklabels(ylabels)
for idx, lbl in enumerate(ax.get_yticklabels()):
    if rows[idx]["is_adopted"] == 1:
        lbl.set_fontweight("bold")

ax.tick_params(axis="both", which="major", length=3.5, width=0.75, labelsize=8.4)
ax.tick_params(axis="x", which="minor", length=2.0, width=0.6, labelsize=0)
ax.grid(True, which="major", linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4")

ax.fill_between([tol_lo, tol_hi], -0.65, 5.55, facecolor=c_teal_fill, alpha=0.30, edgecolor="none", zorder=1.2)
ax.plot([tol_lo, tol_lo], [-0.65, 5.55], color=c_teal, lw=0.75, ls=":", zorder=1.6)
ax.plot([tol_hi, tol_hi], [-0.65, 5.55], color=c_teal, lw=0.75, ls=":", zorder=1.6)
ax.plot([nominal, nominal], [-0.65, 5.55], color="#000000", lw=1.1, ls=(0, (4.5, 3)), zorder=2.2)

cap_h = 0.16
for idx, r in enumerate(rows):
    y = float(idx)
    adopted = r["is_adopted"] == 1
    col = c_red if adopted else c_blue
    fc = c_red_fill if adopted else c_blue_fill
    ec = c_red_edge if adopted else c_blue_edge
    lw = 1.9 if adopted else 1.35

    ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=col, lw=lw, solid_capstyle="round", zorder=3.5)
    ax.plot([r["ci_lo"], r["ci_lo"]], [y - cap_h, y + cap_h], color=col, lw=lw * 0.82, zorder=3.5)
    ax.plot([r["ci_hi"], r["ci_hi"]], [y - cap_h, y + cap_h], color=col, lw=lw * 0.82, zorder=3.5)

    if adopted:
        ax.scatter([r["cover_weighted"]], [y], marker="D", s=50, facecolor=fc, edgecolor=ec, linewidths=1.0, zorder=5.0)
    else:
        ax.scatter([r["cover_weighted"]], [y], marker="o", s=38, facecolor=fc, edgecolor=ec, linewidths=0.9, zorder=4.5)

handles = [
    Line2D([0], [0], color=c_blue, lw=1.35, marker="o", markersize=5.2,
           markerfacecolor=c_blue_fill, markeredgecolor=c_blue_edge, markeredgewidth=0.9,
           label="Candidate 95% cluster CI"),
    Patch(facecolor=c_teal_fill, edgecolor=c_teal, linewidth=0.75, label="i.i.d. binomial strip"),
    Line2D([0], [0], color=c_red, lw=1.7, marker="D", markersize=5.2,
           markerfacecolor=c_red_fill, markeredgecolor=c_red_edge, markeredgewidth=0.95,
           label=r"Adopted $k$ (1.889)"),
    Line2D([0], [0], color="#000000", lw=1.1, ls=(0, (4, 3)), label="Nominal 0.95"),
]
leg = ax.legend(
    handles=handles, loc="upper center", ncol=2, frameon=True, fancybox=False,
    edgecolor="#333333", facecolor="#FFFFFF", framealpha=1.0,
    fontsize=7.3, borderpad=0.4, labelspacing=0.35, columnspacing=1.0, handlelength=2.0,
)
leg.get_frame().set_linewidth(0.75)

ax.set_xlabel("Test-set weighted coverage", fontsize=9.8, labelpad=4.0)

fig.tight_layout()
fig.savefig(os.path.join(BASE_DIR, "panel_a.png"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
