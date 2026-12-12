import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.85,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "text.color": "#000000",
})


def soft_cmap(name, lift):
    base = plt.get_cmap(name)
    xs = np.linspace(0.0, 1.0, 256)
    rgba = base(xs)
    rgba[:, :3] = (1.0 - lift) * rgba[:, :3] + lift
    return LinearSegmentedColormap.from_list(f"{name}_soft", rgba)


def load_data():
    grid = np.load(os.path.join(BASE_DIR, "scene4_uncertainty_125m.npz"))
    lons = grid["lons"]
    lats = grid["lats"]
    u_c = grid["u_c"]

    cast_lon, cast_lat, contemp = [], [], []
    with open(os.path.join(BASE_DIR, "scene4_casts_125m.csv"), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cast_lon.append(float(r["lon"]))
            cast_lat.append(float(r["lat"]))
            contemp.append(int(r["contemporaneous"]) == 1)

    return (
        lons,
        lats,
        u_c,
        np.array(cast_lon),
        np.array(cast_lat),
        np.array(contemp, dtype=bool),
    )


def main():
    lons, lats, u_c, cast_lon, cast_lat, contemp = load_data()
    async_m = ~contemp
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    cmap_uc = soft_cmap("cividis", 0.04)

    fig, ax = plt.subplots(figsize=(4.45, 3.65), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    im = ax.imshow(
        u_c, origin="lower",
        extent=[float(lons[0]), float(lons[-1]), float(lats[0]), float(lats[-1])],
        aspect="equal", cmap=cmap_uc, vmin=1.25, vmax=2.05,
        interpolation="bilinear", zorder=1,
    )
    ax.contour(
        lon_grid, lat_grid, u_c,
        levels=[1.50, 1.75, 1.95, 2.02],
        colors="#FFFFFF", linewidths=0.75, alpha=0.92, zorder=2.2,
    )

    ax.scatter(
        cast_lon[async_m], cast_lat[async_m], s=24.0, marker="D",
        facecolor="none", edgecolor="#222222", linewidths=0.80, alpha=0.85, zorder=3.5,
    )
    ax.scatter(
        cast_lon[contemp], cast_lat[contemp], s=42.0, marker="o",
        facecolor="none", edgecolor="#000000", linewidths=1.35, zorder=4.4,
    )
    ax.scatter(
        cast_lon[contemp], cast_lat[contemp], s=42.0, marker="o",
        facecolor="none", edgecolor="#FFFFFF", linewidths=0.72, zorder=4.6,
    )
    ax.scatter(
        [131.0], [19.0], s=125.0, marker="+",
        color="#FFFFFF", linewidths=3.1, zorder=5.2,
    )
    ax.scatter(
        [131.0], [19.0], s=96.0, marker="+",
        color="#C82423", linewidths=1.85, zorder=5.5,
    )

    ax.set_xlim(128.0, 134.0)
    ax.set_ylim(16.0, 22.0)
    ax.set_xticks([128.0, 130.0, 132.0, 134.0])
    ax.set_xticklabels(["128\u00b0E", "130\u00b0E", "132\u00b0E", "134\u00b0E"])
    ax.set_xticks([129.0, 131.0, 133.0], minor=True)
    ax.set_yticks([16.0, 18.0, 20.0, 22.0])
    ax.set_yticklabels(["16\u00b0N", "18\u00b0N", "20\u00b0N", "22\u00b0N"])
    ax.set_yticks([17.0, 19.0, 21.0], minor=True)
    ax.tick_params(axis="both", which="major", labelsize=9.2, length=3.8, width=0.80)
    ax.tick_params(axis="both", which="minor", length=2.2, width=0.65)

    ax.set_xlabel("Longitude", fontsize=10.2, labelpad=5.0)
    ax.set_ylabel("Latitude", fontsize=10.2, labelpad=5.0)

    handles = [
        Line2D(
            [0], [0], color="none", marker="o", markersize=5.8,
            markerfacecolor="#FFFFFF", markeredgecolor="#000000", markeredgewidth=1.0,
            label=r"Argo ($|\Delta t| \leq 3$ d)",
        ),
        Line2D(
            [0], [0], color="none", marker="D", markersize=5.2,
            markerfacecolor="none", markeredgecolor="#222222", markeredgewidth=0.9,
            label=r"Argo ($|\Delta t| > 3$ d)",
        ),
        Line2D(
            [0], [0], color="none", marker="+", markersize=7.2,
            markeredgecolor="#C82423", markeredgewidth=1.7,
            label="Query (131\u00b0E, 19\u00b0N)",
        ),
    ]
    leg = ax.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.025, 0.77),
        frameon=True, fancybox=False, facecolor="#FFFFFF", edgecolor="#333333",
        framealpha=1.0, fontsize=8.0, handlelength=1.4, handletextpad=0.5,
        borderpad=0.40, labelspacing=0.34,
    )
    leg.get_frame().set_linewidth(0.70)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5.6%", pad=0.12)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_ticks([1.25, 1.45, 1.65, 1.85, 2.05])
    cbar.set_ticklabels(["1.25", "1.45", "1.65", "1.85", "2.05"])
    cbar.ax.tick_params(labelsize=9.0, length=3.4, width=0.75, direction="out", color="#000000")
    cbar.outline.set_edgecolor("#000000")
    cbar.outline.set_linewidth(0.85)
    cbar.set_label(r"Combined uncertainty $u_{\mathrm{c}}$ (m/s)", fontsize=10.0, labelpad=6.0)

    out_path = os.path.join(BASE_DIR, "panel_b.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    main()
