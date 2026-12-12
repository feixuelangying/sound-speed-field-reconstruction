import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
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
    xs, ym, ysd = [], [], []
    path = os.path.join(BASE_DIR, "seed_convergence.csv")
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            xs.append(float(r["n_seeds"]))
            ym.append(float(r["cover_mean"]))
            sd_raw = r["cover_std_across_seeds"].strip()
            ysd.append(0.0 if sd_raw == "" else float(sd_raw))
    return np.array(xs), np.array(ym), np.array(ysd)


def main():
    xs, ym, ysd = load_data()

    fig, ax = plt.subplots(figsize=(4.4, 3.35), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_axisbelow(True)
    ax.grid(True, linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4", zorder=0)

    ax.axhline(0.950, color="#000000", linestyle=(0, (5, 3.5)), linewidth=0.95, alpha=0.88, zorder=2.5)
    ax.axvline(5.0, color="#C82423", linestyle=(0, (5, 3.5)), linewidth=0.90, alpha=0.82, zorder=2.5)

    mask = xs >= 2
    ax.fill_between(
        xs[mask], ym[mask] - ysd[mask], ym[mask] + ysd[mask],
        facecolor=to_rgba("#5B9BD5", 0.28),
        edgecolor=to_rgba("#1F5AA6", 0.55), linewidth=0.65, zorder=3,
    )
    ax.plot(xs, ym, color="#1F5AA6", linewidth=1.50, zorder=4)
    ax.scatter(
        xs, ym, marker="o", s=30,
        facecolor="#5B9BD5", edgecolor="#1F4E79", linewidths=0.90, zorder=5,
    )
    ax.scatter(
        [5.0], [ym[4]], marker="o", s=62,
        facecolor="#D95F59", edgecolor="#8E1B1A", linewidths=1.05, zorder=6,
    )

    ax.text(
        5.25, 0.9544, f"5-seed: {ym[4]:.4f} \u00b1 {ysd[4]:.4f}",
        ha="left", va="center", fontsize=8.3, color="#C82423", zorder=6,
    )

    ax.set_xlim(0.4, 10.6)
    ax.set_ylim(0.944, 0.976)
    ax.set_xticks(np.arange(1, 11))
    ax.set_yticks([0.945, 0.950, 0.955, 0.960, 0.965, 0.970, 0.975])
    ax.set_yticklabels(["0.945", "0.950", "0.955", "0.960", "0.965", "0.970", "0.975"])
    ax.tick_params(axis="both", which="major", labelsize=9.0, length=3.8, width=0.80)

    ax.set_xlabel("Number of split seeds", fontsize=10.0, labelpad=5.0)
    ax.set_ylabel("Cumulative 95% coverage", fontsize=10.0, labelpad=5.0)

    handles = [
        Line2D(
            [0], [0], color="#1F5AA6", linewidth=1.45, marker="o", markersize=5.2,
            markerfacecolor="#5B9BD5", markeredgecolor="#1F4E79", markeredgewidth=0.85,
            label="Running mean \u00b1 1 SD",
        ),
        Line2D(
            [0], [0], color="#C82423", linewidth=1.20, linestyle=(0, (4, 3)), marker="o", markersize=5.6,
            markerfacecolor="#D95F59", markeredgecolor="#8E1B1A", markeredgewidth=0.90,
            label="Adopted 5-seed split",
        ),
        Line2D([0], [0], color="#000000", linewidth=1.0, linestyle=(0, (4.5, 3)), label="0.950 nominal"),
    ]
    leg = ax.legend(
        handles=handles, loc="upper left", frameon=True, fancybox=False,
        facecolor="#FFFFFF", edgecolor="#333333", framealpha=1.0,
        fontsize=8.2, handlelength=2.0, borderpad=0.42, labelspacing=0.34,
    )
    leg.get_frame().set_linewidth(0.70)

    out_path = os.path.join(BASE_DIR, "panel_b.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    main()
