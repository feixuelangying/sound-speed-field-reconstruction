import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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


def load_data():
    xs, labels, ys = [], [], []
    domain_mean = None
    path = os.path.join(BASE_DIR, "near_obs_contraction_bins.csv")
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            xs.append(float(r["bin_idx"]))
            lbl = r["distance_bin_km"].replace("<=", "\u2264").replace("-", "\u2013")
            labels.append(lbl)
            ys.append(float(r["ur_variance_share_pct"]))
            domain_mean = float(r["domain_mean_ur_share_pct"])
    return np.array(xs), labels, np.array(ys), domain_mean


def main():
    xs, labels, ys, domain_mean = load_data()

    fig, ax = plt.subplots(figsize=(3.85, 3.85), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_axisbelow(True)
    ax.grid(True, linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4", zorder=0)

    ax.axhline(domain_mean, color="#000000", linestyle=(0, (5, 3.5)), linewidth=0.95, alpha=0.90, zorder=2.5)
    ax.plot(xs, ys, color="#1F5AA6", linewidth=1.75, zorder=3.5)
    ax.scatter(
        xs[1:], ys[1:], s=42.0, facecolor="#FFFFFF", edgecolor="#1F5AA6",
        linewidths=1.20, zorder=4.5,
    )
    ax.scatter(
        [xs[0]], [ys[0]], s=54.0, facecolor="#C82423", edgecolor="#000000",
        linewidths=0.90, zorder=5.2,
    )

    halo = {"facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.85, "pad": 0.6}
    ax.text(
        xs[0] + 0.24, ys[0], f"{ys[0]:.1f}%",
        ha="left", va="center", fontsize=8.8, fontweight="bold", color="#C82423", bbox=halo, zorder=6,
    )
    ax.text(
        xs[1] + 0.24, ys[1] - 0.35, f"{ys[1]:.1f}%",
        ha="left", va="center", fontsize=8.5, color="#000000", bbox=halo, zorder=6,
    )
    ax.text(
        xs[5] - 0.05, ys[5] + 1.05, f"{ys[5]:.1f}%",
        ha="center", va="bottom", fontsize=8.5, color="#000000", bbox=halo, zorder=6,
    )

    ax.set_xlim(-0.52, 5.52)
    ax.set_ylim(48.0, 74.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_yticks([50.0, 55.0, 60.0, 65.0, 70.0])
    ax.set_yticklabels(["50", "55", "60", "65", "70"])
    ax.set_yticks([52.5, 57.5, 62.5, 67.5, 72.5], minor=True)
    ax.tick_params(axis="both", which="major", labelsize=8.8, length=3.8, width=0.80)
    ax.tick_params(axis="y", which="minor", length=2.2, width=0.65)

    ax.set_xlabel(r"Nearest input distance $d_{\mathrm{h}}$ (km)", fontsize=10.2, labelpad=5.0)
    ax.set_ylabel(r"$u_{\mathrm{r}}^{2}$ variance share (%)", fontsize=10.2, labelpad=5.0)

    handles = [
        Line2D(
            [0], [0], color="#1F5AA6", linewidth=1.60, marker="o", markersize=5.2,
            markerfacecolor="#FFFFFF", markeredgecolor="#1F5AA6", markeredgewidth=1.05,
            label=r"Binned $u_{\mathrm{r}}^{2}$ share",
        ),
        Line2D(
            [0], [0], color="none", marker="o", markersize=5.6,
            markerfacecolor="#C82423", markeredgecolor="#000000", markeredgewidth=0.85,
            label="Nearest 10% (\u22643.3 km)",
        ),
        Line2D(
            [0], [0], color="#000000", linewidth=1.0, linestyle=(0, (4.5, 3)),
            label=f"Domain mean ({domain_mean:.1f}%)",
        ),
    ]
    leg = ax.legend(
        handles=handles, loc="lower right", frameon=True, fancybox=False,
        facecolor="#FFFFFF", edgecolor="#333333", framealpha=1.0,
        fontsize=8.0, handlelength=1.8, borderpad=0.40, labelspacing=0.34,
    )
    leg.get_frame().set_linewidth(0.70)

    out_path = os.path.join(BASE_DIR, "panel_e.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    main()
