import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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
    grid = np.load(os.path.join(BASE_DIR, "scene4_sound_speed_125m.npz"))
    lons = grid["lons"]
    lats = grid["lats"]
    s_hat = grid["s_hat"]

    cast_lon, cast_lat, contemp = [], [], []
    with open(os.path.join(BASE_DIR, "scene4_casts_125m.csv"), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cast_lon.append(float(r["lon"]))
            cast_lat.append(float(r["lat"]))
            contemp.append(int(r["contemporaneous"]) == 1)

    return (
        lons,
        lats,
        s_hat,
        np.array(cast_lon),
        np.array(cast_lat),
        np.array(contemp, dtype=bool),
    )


def main():
    lons, lats, s_hat, cast_lon, cast_lat, contemp = load_data()
    async_m = ~contemp
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    cmap_s = soft_cmap("viridis", 0.12)

    fig, ax = plt.subplots(figsize=(4.45, 3.65), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    im = ax.imshow(
        s_hat, origin="lower",
        extent=[float(lons[0]), float(lons[-1]), float(lats[0]), float(lats[-1])],
        aspect="equal", cmap=cmap_s, vmin=1527.0, vmax=1541.0,
        interpolation="bilinear", zorder=1,
    )
    ax.contour(
        lon_grid, lat_grid, s_hat,
        levels=[1528, 1530, 1532, 1534, 1536, 1538, 1540],
        colors="#FFFFFF", linewidths=0.65, alpha=0.72, zorder=2,
    )

    ax.scatter(
        cast_lon[async_m], cast_lat[async_m], s=24.0, marker="D",
        facecolor="none", edgecolor="#FFFFFF", linewidths=1.55, alpha=0.85, zorder=3.5,
    )
    ax.scatter(
        cast_lon[async_m], cast_lat[async_m], s=24.0, marker="D",
        facecolor="none", edgecolor="#1A1A1A", linewidths=0.80, zorder=3.8,
    )
    ax.scatter(
        cast_lon[contemp], cast_lat[contemp], s=44.0, marker="o",
        facecolor="#FFFFFF", edgecolor="#000000", linewidths=1.10, zorder=4.5,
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

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5.6%", pad=0.12)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_ticks([1528.0, 1531.0, 1534.0, 1537.0, 1540.0])
    cbar.set_ticklabels(["1528", "1531", "1534", "1537", "1540"])
    cbar.ax.tick_params(labelsize=9.0, length=3.4, width=0.75, direction="out", color="#000000")
    cbar.outline.set_edgecolor("#000000")
    cbar.outline.set_linewidth(0.85)
    cbar.set_label(r"Sound speed $\hat{s}$ (m/s)", fontsize=10.0, labelpad=6.0)

    out_path = os.path.join(BASE_DIR, "panel_a.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    main()
