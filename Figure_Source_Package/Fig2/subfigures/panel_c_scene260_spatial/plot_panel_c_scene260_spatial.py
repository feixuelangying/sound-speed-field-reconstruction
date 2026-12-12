import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as MplPolygon, Rectangle
import matplotlib.patheffects as pe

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
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#F7FAFD",
})

C_BLUE_FILL = "#5B9BD5"
C_BLUE_EDGE = "#1F4E79"
C_RED = "#C82423"
C_RED_FILL = "#D95F59"
C_RED_EDGE = "#8E1B1A"
C_TEAL = "#167D6B"
C_TEAL_FILL = "#78C2B4"
C_LAND_FILL = "#EAE8E3"
C_LAND_EDGE = "#555555"
C_OCEAN_BG = "#F7FAFD"

def load_points(fname):
    lons, lats, t64s = [], [], []
    with open(os.path.join(BASE_DIR, fname), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lons.append(float(r["lon"]))
            lats.append(float(r["lat"]))
            t64s.append(float(r["t64"]))
    return np.array(lons, dtype=float), np.array(lats, dtype=float), np.array(t64s, dtype=float)

lon_a, lat_a, _ = load_points("scene260_input_a.csv")
lon_b, lat_b, _ = load_points("scene260_ref_b.csv")
lon_c, lat_c, t64_c = load_points("scene260_ctd.csv")

with open(os.path.join(BASE_DIR, "land_polygons.json"), "r", encoding="utf-8") as f:
    land_polys = json.load(f)

fig, ax = plt.subplots(figsize=(5.1, 3.5))
ax.set_xlim(126.5, 135.5)
ax.set_ylim(22.0, 28.0)
ax.set_aspect("equal", adjustable="box")

for poly in land_polys:
    ax.add_patch(
        MplPolygon(
            np.asarray(poly["exterior"], dtype=float),
            closed=True,
            facecolor=C_LAND_FILL,
            edgecolor=C_LAND_EDGE,
            linewidth=0.65,
            zorder=5,
        )
    )
    for hole in poly["interiors"]:
        ax.add_patch(
            MplPolygon(
                np.asarray(hole, dtype=float),
                closed=True,
                facecolor=C_OCEAN_BG,
                edgecolor=C_LAND_EDGE,
                linewidth=0.45,
                zorder=6,
            )
        )

ax.plot([131.0, 131.0], [22.0, 28.0], color="#9AA6B2", linewidth=0.6, linestyle=(0, (3.0, 3.0)), zorder=6)
ax.plot([128.0, 134.0], [25.0, 25.0], color="#9AA6B2", linewidth=0.6, linestyle=(0, (3.0, 3.0)), zorder=6)
ax.add_patch(
    Rectangle(
        (128.0, 22.0),
        6.0,
        6.0,
        facecolor="none",
        edgecolor=C_RED,
        linewidth=1.25,
        linestyle=(0, (5.5, 3.0)),
        zorder=7,
    )
)

ord_c = np.argsort(t64_c)
ax.plot(lon_c[ord_c], lat_c[ord_c], color=C_TEAL, linewidth=1.0, alpha=0.82, zorder=8)
ax.scatter(
    lon_c,
    lat_c,
    s=32.0,
    marker="^",
    facecolor=C_TEAL_FILL,
    edgecolor="#000000",
    linewidth=0.65,
    zorder=9,
)
ax.scatter(
    lon_a,
    lat_a,
    s=38.0,
    marker="o",
    facecolor=C_BLUE_FILL,
    edgecolor=C_BLUE_EDGE,
    linewidth=0.8,
    zorder=10,
)
ax.scatter(
    lon_b,
    lat_b,
    s=34.0,
    marker="s",
    facecolor=C_RED_FILL,
    edgecolor=C_RED_EDGE,
    linewidth=0.8,
    zorder=11,
)

ax.text(
    128.18,
    22.22,
    "Scene 260 (6° × 6°)",
    color=C_RED,
    fontsize=8.2,
    fontweight="bold",
    ha="left",
    va="bottom",
    zorder=12,
    path_effects=[pe.withStroke(linewidth=2.2, foreground="#FFFFFF")],
)

ax.set_xticks([128, 130, 132, 134])
ax.set_xticklabels(["128°E", "130°E", "132°E", "134°E"], fontsize=8.8)
ax.set_xticks([127, 129, 131, 133, 135], minor=True)
ax.set_yticks([22, 24, 26, 28])
ax.set_yticklabels(["22°N", "24°N", "26°N", "28°N"], fontsize=8.8)
ax.set_yticks([23, 25, 27], minor=True)
ax.set_xlabel("Longitude", fontsize=9.8, labelpad=4)
ax.set_ylabel("Latitude", fontsize=9.8, labelpad=4)

handles = [
    Line2D([0], [0], marker="o", linestyle="none", markersize=6.0, markerfacecolor=C_BLUE_FILL, markeredgecolor=C_BLUE_EDGE, markeredgewidth=0.8, label=f"Input A ({len(lon_a)}, 2/3)"),
    Line2D([0], [0], marker="s", linestyle="none", markersize=5.6, markerfacecolor=C_RED_FILL, markeredgecolor=C_RED_EDGE, markeredgewidth=0.8, label=f"Ref. B ({len(lon_b)}, 1/3)"),
    Line2D([0], [0], marker="^", linestyle="none", markersize=6.0, markerfacecolor=C_TEAL_FILL, markeredgecolor="#000000", markeredgewidth=0.65, label=f"External CTD ({len(lon_c)})"),
]
leg = ax.legend(
    handles=handles,
    loc="upper right",
    frameon=True,
    facecolor="#FFFFFF",
    edgecolor="#333333",
    framealpha=1.0,
    fancybox=False,
    fontsize=8.0,
    handletextpad=0.5,
    borderpad=0.45,
    labelspacing=0.38,
)
leg.get_frame().set_linewidth(0.65)

out_path = os.path.join(BASE_DIR, "panel_c_scene260_spatial.png")
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
