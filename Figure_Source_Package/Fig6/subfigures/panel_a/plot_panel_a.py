import csv
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
with open(os.path.join(BASE_DIR, "rmse_wilcoxon.csv"), "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        p_raw = row["wilcoxon_p"].strip()
        p_val = None if p_raw == "" else float(p_raw)
        rows.append({
            "method": row["method"],
            "short": row["short_name"],
            "rmse": float(row["rmse"]),
            "p": p_val,
        })


def format_p(method, p_val):
    if method == "ours":
        return "Ref."
    if p_val is None or math.isnan(p_val):
        return "Same est."
    if p_val >= 0.01:
        return f"{p_val:.3f}"
    exp = int(math.floor(math.log10(p_val)))
    mant = p_val / (10.0 ** exp)
    return rf"${mant:.1f}\times 10^{{-{abs(exp)}}}$"


c_blue_line = "#1F5AA6"
c_blue_fill = "#5B9BD5"
c_blue_edge = "#1F4E79"
c_red_line = "#C82423"
c_red_fill = "#D95F59"
c_red_edge = "#8E1B1A"

n = len(rows)
ours_rmse = [r["rmse"] for r in rows if r["method"] == "ours"][0]

fig, ax = plt.subplots(figsize=(3.7, 3.85), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
ax.set_facecolor("#FFFFFF")
ax.set_axisbelow(True)

ax.set_xlim(1.50, 3.25)
ax.set_ylim(-0.65, 7.95)
ax.set_xticks([1.6, 1.8, 2.0, 2.2, 2.4])
ax.set_xticklabels(["1.6", "1.8", "2.0", "2.2", "2.4"])
ax.set_xticks([1.7, 1.9, 2.1, 2.3], minor=True)
ax.set_yticks([float(n - 1 - i) for i in range(n)])
ax.set_yticklabels([r["short"] for r in rows])
ax.tick_params(axis="both", which="major", length=3.5, width=0.75, labelsize=8.6)
ax.tick_params(axis="x", which="minor", length=2.0, width=0.6, labelsize=0)
ax.xaxis.grid(True, which="major", linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4")
ax.yaxis.grid(False)

ax.axvline(ours_rmse, color=c_red_line, lw=1.05, ls=(0, (4.5, 3)), alpha=0.9, zorder=2.2)
ax.axvline(2.60, color="#CCCCCC", lw=0.65, ls=(0, (3, 3)), zorder=1.5)

ax.text(
    3.20, 7.62, r"Scene $p$",
    fontsize=7.8, fontweight="bold", color="#000000", ha="right", va="center", zorder=5.5,
)

for i, r in enumerate(rows):
    y = float(n - 1 - i)
    val = r["rmse"]
    is_ours = r["method"] == "ours"
    stem_c = c_red_line if is_ours else c_blue_line
    fc = c_red_fill if is_ours else c_blue_fill
    ec = c_red_edge if is_ours else c_blue_edge

    ax.plot([1.50, val], [y, y], color=stem_c, lw=1.85 if is_ours else 1.5, solid_capstyle="butt", zorder=3.0)
    ax.scatter(
        [val], [y], marker="o", s=48 if is_ours else 38,
        facecolor=fc, edgecolor=ec, linewidths=1.05 if is_ours else 0.9, zorder=5.0,
    )
    ax.text(
        val + 0.055, y, f"{val:.3f}",
        fontsize=7.6, fontweight="bold" if is_ours else "normal",
        color=c_red_line if is_ours else "#000000", ha="left", va="center", zorder=5.5,
    )
    ax.text(
        3.20, y, format_p(r["method"], r["p"]),
        fontsize=7.5, fontweight="bold" if is_ours else "normal",
        color=c_red_line if is_ours else "#000000", ha="right", va="center", zorder=5.5,
    )

ax.set_xlabel("Band-weighted RMSE (m/s)", fontsize=9.6, labelpad=4.0)

fig.tight_layout()
fig.savefig(os.path.join(BASE_DIR, "panel_a.png"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
