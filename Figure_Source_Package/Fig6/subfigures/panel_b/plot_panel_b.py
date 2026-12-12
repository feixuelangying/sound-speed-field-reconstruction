import csv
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

pts = {}
with open(os.path.join(BASE_DIR, "pareto_coverage_mpiw.csv"), "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        pts[row["method"]] = {
            "short": row["short_name"],
            "mpiw": float(row["mpiw"]),
            "cov": float(row["cov"]),
        }

c_blue_fill = "#5B9BD5"
c_blue_edge = "#1F4E79"
c_red_fill = "#D95F59"
c_red_edge = "#8E1B1A"
c_red_line = "#C82423"
c_teal_fill = "#78C2B4"
c_teal_edge = "#115E50"
c_orange_fill = "#F2AE66"
c_orange_edge = "#A64D04"
c_gray_fill = "#BFBFBF"

marker_style = {
    "ours": ("o", 68, c_red_fill, c_red_edge, 1.15, 10),
    "B7_gum": ("D", 44, c_teal_fill, c_teal_edge, 1.0, 7),
    "B6_constu": ("s", 44, c_teal_fill, c_teal_edge, 1.0, 7),
    "B4_enoi": ("^", 48, c_blue_fill, c_blue_edge, 1.0, 7),
    "B1_hycom": ("s", 44, c_blue_fill, c_blue_edge, 1.0, 7),
    "B5_dl": ("D", 44, c_orange_fill, c_orange_edge, 1.0, 7),
    "B2_okrig": ("v", 48, c_blue_fill, c_blue_edge, 1.0, 7),
    "B3_eof": ("^", 52, c_gray_fill, "#000000", 1.05, 8),
}

fig, (ax_top, ax_bot) = plt.subplots(
    2, 1, sharex=True, figsize=(3.9, 3.85), dpi=300,
    gridspec_kw={"height_ratios": [37.5, 13.0], "hspace": 0.085},
)
fig.patch.set_facecolor("#FFFFFF")

for ax in (ax_top, ax_bot):
    ax.set_facecolor("#FFFFFF")
    ax.set_axisbelow(True)
    ax.set_xlim(1.0, 14.8)
    ax.set_xticks([2, 4, 6, 8, 10, 12, 14])
    ax.grid(True, which="major", linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4")

ax_top.set_ylim(0.896, 0.992)
ax_top.set_yticks([0.90, 0.92, 0.94, 0.96, 0.98])
ax_top.set_yticklabels(["0.90", "0.92", "0.94", "0.96", "0.98"])
ax_top.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
ax_top.tick_params(axis="y", which="major", length=3.5, width=0.75, labelsize=8.6)
ax_top.spines["bottom"].set_linestyle((0, (4, 3)))
ax_top.spines["bottom"].set_color("#999999")
ax_top.spines["bottom"].set_linewidth(0.6)

ax_bot.set_ylim(0.590, 0.672)
ax_bot.set_yticks([0.60, 0.65])
ax_bot.set_yticklabels(["0.60", "0.65"])
ax_bot.tick_params(axis="both", which="major", length=3.5, width=0.75, labelsize=8.6)
ax_bot.spines["top"].set_linestyle((0, (4, 3)))
ax_bot.spines["top"].set_color("#999999")
ax_bot.spines["top"].set_linewidth(0.6)

d_x = 0.022
d_y_top = 0.022
d_y_bot = d_y_top * (37.5 / 13.0)
kw_top = dict(transform=ax_top.transAxes, color="#000000", clip_on=False, lw=0.95)
kw_bot = dict(transform=ax_bot.transAxes, color="#000000", clip_on=False, lw=0.95)
ax_top.plot((-d_x, +d_x), (-d_y_top, +d_y_top), **kw_top)
ax_top.plot((1 - d_x, 1 + d_x), (-d_y_top, +d_y_top), **kw_top)
ax_bot.plot((-d_x, +d_x), (1 - d_y_bot, 1 + d_y_bot), **kw_bot)
ax_bot.plot((1 - d_x, 1 + d_x), (1 - d_y_bot, 1 + d_y_bot), **kw_bot)

ax_top.axhline(0.95, color="#000000", lw=1.05, ls=(0, (4.5, 3)), alpha=0.88, zorder=2.5)
ax_top.text(1.35, 0.9522, "0.95 nominal", fontsize=7.6, fontstyle="italic", color="#000000", ha="left", va="bottom", zorder=6)

px = [pts["ours"]["mpiw"], pts["B6_constu"]["mpiw"], pts["B7_gum"]["mpiw"]]
py = [pts["ours"]["cov"], pts["B6_constu"]["cov"], pts["B7_gum"]["cov"]]
ax_top.plot(px, py, color=c_red_line, lw=1.0, ls=":", alpha=0.75, zorder=3)

for m, info in pts.items():
    if info["cov"] < 0.80:
        continue
    mk, sz, fc, ec, lw, zo = marker_style[m]
    ax_top.scatter([info["mpiw"]], [info["cov"]], marker=mk, s=sz, facecolor=fc, edgecolor=ec, linewidths=lw, zorder=zo)

label_offsets = {
    "ours": (-0.42, -0.0068, "right", True, c_red_line),
    "B7_gum": (0.48, 0.0018, "left", False, "#000000"),
    "B6_constu": (-0.48, 0.0002, "right", False, "#000000"),
    "B4_enoi": (0.48, 0.0022, "left", False, "#000000"),
    "B1_hycom": (-0.25, -0.0072, "center", False, "#000000"),
    "B5_dl": (0.25, -0.0072, "center", False, "#000000"),
    "B2_okrig": (-0.42, 0.0052, "right", False, "#000000"),
}
for m, (dx, dy, ha, bold, col_t) in label_offsets.items():
    info = pts[m]
    ax_top.text(
        info["mpiw"] + dx, info["cov"] + dy, info["short"],
        fontsize=8.0, fontweight="bold" if bold else "normal",
        color=col_t, ha=ha, va="center", zorder=12,
    )

eof = pts["B3_eof"]
mk, sz, fc, ec, lw, zo = marker_style["B3_eof"]
ax_bot.scatter([eof["mpiw"]], [eof["cov"]], marker=mk, s=sz, facecolor=fc, edgecolor=ec, linewidths=lw, zorder=zo)
ax_bot.text(
    eof["mpiw"] + 0.55, eof["cov"], f"B3 EOF ({eof['mpiw']:.2f} m/s, {eof['cov']:.3f})",
    fontsize=8.0, color="#000000", ha="left", va="center", zorder=12,
)

ax_bot.set_xlabel("Mean 95% interval width, MPIW (m/s)", fontsize=9.6, labelpad=4.0)
fig.supylabel("Empirical 95% coverage", fontsize=9.6, x=0.01)

fig.subplots_adjust(left=0.19, right=0.97, top=0.97, bottom=0.13)
fig.savefig(os.path.join(BASE_DIR, "panel_b.png"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
