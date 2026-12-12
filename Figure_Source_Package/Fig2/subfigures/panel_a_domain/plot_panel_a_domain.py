import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#F7FAFD",
})

C_RED = "#C82423"
C_TEAL = "#167D6B"
C_TEAL_FILL = "#78C2B4"
C_LAND_FILL = "#EAE8E3"
C_LAND_EDGE = "#555555"
C_OCEAN_BG = "#F7FAFD"

DENSITY_CMAP = LinearSegmentedColormap.from_list(
    "argo_density_blue",
    [
        (0.00, "#F7FAFD"),
        (0.18, "#D6E8F8"),
        (0.42, "#95C2E8"),
        (0.68, "#4E8AC4"),
        (0.88, "#255B98"),
        (1.00, "#12345E"),
    ],
    N=256,
)

with open(os.path.join(BASE_DIR, "domain_meta.json"), "r", encoding="utf-8") as f:
    meta = json.load(f)

with open(os.path.join(BASE_DIR, "land_polygons.json"), "r", encoding="utf-8") as f:
    land_polys = json.load(f)

cells = []
with open(os.path.join(BASE_DIR, "argo_density_3deg.csv"), "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        cells.append((float(r["lon0"]), float(r["lon1"]), float(r["lat0"]), float(r["lat1"]), float(r["argo_count"])))

ctd_lon, ctd_lat, ctd_cruise, ctd_t64, ctd_in = [], [], [], [], []
with open(os.path.join(BASE_DIR, "ctd_stations.csv"), "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        ctd_lon.append(float(r["lon"]))
        ctd_lat.append(float(r["lat"]))
        ctd_cruise.append(r["cruise"])
        ctd_t64.append(float(r["t64"]))
        ctd_in.append(int(r["in_hycom"]))

ctd_lon = np.array(ctd_lon, dtype=float)
ctd_lat = np.array(ctd_lat, dtype=float)
ctd_cruise = np.array(ctd_cruise)
ctd_t64 = np.array(ctd_t64, dtype=float)
ctd_in = np.array(ctd_in, dtype=bool)

anchors = []
with open(os.path.join(BASE_DIR, "anchor_boxes.csv"), "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        anchors.append((
            r["tag"],
            float(r["lon0"]),
            float(r["lon1"]),
            float(r["lat0"]),
            float(r["lat1"]),
            float(r["label_lon"]),
            float(r["label_lat"]),
        ))

vmax = float(meta["vmax_density"])

fig, ax = plt.subplots(figsize=(5.1, 3.65))
ax.set_xlim(110.0, 140.0)
ax.set_ylim(10.0, 30.0)
ax.set_aspect("equal", adjustable="box")

for x0, x1, y0, y1, val in cells:
    rgba = DENSITY_CMAP(min(val / vmax, 1.0))
    ax.add_patch(
        Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=rgba, edgecolor="#FFFFFF", linewidth=0.35, zorder=2)
    )

for poly in land_polys:
    ax.add_patch(
        MplPolygon(
            np.asarray(poly["exterior"], dtype=float),
            closed=True,
            facecolor=C_LAND_FILL,
            edgecolor=C_LAND_EDGE,
            linewidth=0.6,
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

for glon in (116.0, 122.0, 128.0, 134.0):
    is_div = glon == 128.0
    ax.axvline(
        glon,
        color="#000000" if is_div else "#555555",
        linewidth=1.05 if is_div else 0.55,
        linestyle=(0, (5.0, 2.8)) if is_div else (0, (3.2, 2.8)),
        alpha=0.88 if is_div else 0.55,
        zorder=7,
    )

for glat in (16.0, 22.0, 28.0):
    ax.axhline(
        glat,
        color="#555555",
        linewidth=0.55,
        linestyle=(0, (3.2, 2.8)),
        alpha=0.55,
        zorder=7,
    )

for cr in np.unique(ctd_cruise):
    idx = np.where(ctd_cruise == cr)[0]
    order = idx[np.argsort(ctd_t64[idx])]
    ax.plot(ctd_lon[order], ctd_lat[order], color=C_TEAL, linewidth=0.8, alpha=0.78, zorder=8)

ax.scatter(
    ctd_lon[ctd_in],
    ctd_lat[ctd_in],
    s=20.0,
    marker="^",
    facecolor=C_TEAL_FILL,
    edgecolor="#000000",
    linewidth=0.55,
    zorder=10,
)
ax.scatter(
    ctd_lon[~ctd_in],
    np.minimum(ctd_lat[~ctd_in], 29.78),
    s=20.0,
    marker="^",
    facecolor="#FFFFFF",
    edgecolor=C_TEAL,
    linewidth=0.75,
    zorder=10,
)

for tag, lo0, lo1, la0, la1, tx, ty in anchors:
    ax.add_patch(
        Rectangle(
            (lo0 + 0.08, la0 + 0.08),
            (lo1 - lo0) - 0.16,
            (la1 - la0) - 0.16,
            facecolor="none",
            edgecolor=C_RED,
            linewidth=1.25,
            zorder=11,
        )
    )
    ax.text(
        tx,
        ty,
        tag,
        color=C_RED,
        fontsize=7.6,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=12,
        path_effects=[pe.withStroke(linewidth=2.2, foreground="#FFFFFF")],
    )

trans_x = ax.get_xaxis_transform()
for xa, xb, lbl in [
    (110.2, 127.6, f"West ({meta['west_scenes']} scenes)"),
    (128.4, 139.8, f"East ({meta['east_scenes']} scenes)"),
]:
    ax.plot([xa, xa, xb, xb], [1.022, 1.045, 1.045, 1.022], transform=trans_x, color="#000000", linewidth=0.8, clip_on=False)
    ax.text(0.5 * (xa + xb), 1.062, lbl, transform=trans_x, fontsize=8.4, color="#000000", ha="center", va="bottom", clip_on=False)

ax_leg = ax.inset_axes([0.022, 0.685, 0.39, 0.29], zorder=15)
ax_leg.set_xlim(0.0, 1.0)
ax_leg.set_ylim(0.0, 1.0)
ax_leg.set_xticks([])
ax_leg.set_yticks([])
ax_leg.set_facecolor("#FFFFFF")
for sp in ax_leg.spines.values():
    sp.set_edgecolor("#333333")
    sp.set_linewidth(0.7)

ax_leg.text(0.50, 0.87, "Argo profiles / 3° cell", fontsize=7.2, ha="center", va="center", color="#000000")
grad = np.linspace(0.0, 1.0, 256)[None, :]
ax_leg.imshow(grad, aspect="auto", cmap=DENSITY_CMAP, extent=(0.08, 0.92, 0.59, 0.74), zorder=2)
ax_leg.add_patch(Rectangle((0.08, 0.59), 0.84, 0.15, facecolor="none", edgecolor="#000000", linewidth=0.65, zorder=3))
for frac, tlbl in [(0.0, "0"), (1.0 / 3.0, "400"), (2.0 / 3.0, "800"), (1.0, "1200")]:
    tx = 0.08 + frac * 0.84
    ax_leg.plot([tx, tx], [0.59, 0.54], color="#000000", linewidth=0.6, zorder=3)
    ax_leg.text(tx, 0.44, tlbl, fontsize=6.6, ha="center", va="center", color="#000000")

ax_leg.scatter([0.13], [0.19], s=26.0, marker="^", facecolor=C_TEAL_FILL, edgecolor="#000000", linewidth=0.6, zorder=4)
ax_leg.text(0.20, 0.19, f"CTD ({meta['ctd_total']})", fontsize=7.0, ha="left", va="center", color="#000000")
ax_leg.add_patch(Rectangle((0.55, 0.12), 0.09, 0.14, facecolor="none", edgecolor=C_RED, linewidth=1.1, zorder=4))
ax_leg.text(0.67, 0.19, "Anchors", fontsize=7.0, ha="left", va="center", color="#000000")

ax.set_xticks([110, 116, 122, 128, 134, 140])
ax.set_xticklabels(["110°E", "116°E", "122°E", "128°E", "134°E", "140°E"], fontsize=8.8)
ax.set_yticks([10, 16, 22, 28])
ax.set_yticklabels(["10°N", "16°N", "22°N", "28°N"], fontsize=8.8)
ax.set_xlabel("Longitude", fontsize=9.8, labelpad=4)
ax.set_ylabel("Latitude", fontsize=9.8, labelpad=4)

out_path = os.path.join(BASE_DIR, "panel_a_domain.png")
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
