import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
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
    rows = []
    path = os.path.join(BASE_DIR, "grid_sensitivity.csv")
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "sid": int(r["sid"]),
                "grid": r["grid"],
                "width_mean": float(r["width_mean"]),
                "width_thermocline": float(r["width_thermocline"]),
                "width_deep": float(r["width_deep"]),
            })
    return rows


def main():
    rows = load_data()
    cats = ["width_mean", "width_thermocline", "width_deep"]
    cat_labels = ["Overall", "Thermocline", "Deep"]

    ref_vals = {c: [r[c] for r in rows if r["grid"] == "refined"] for c in cats}
    uni_vals = {c: [r[c] for r in rows if r["grid"] == "uniform100"] for c in cats}
    ref_means = [float(np.mean(ref_vals[c])) for c in cats]
    uni_means = [float(np.mean(uni_vals[c])) for c in cats]
    ref_tops = [float(max(ref_means[i], max(ref_vals[c]))) for i, c in enumerate(cats)]
    uni_tops = [float(max(uni_means[i], max(uni_vals[c]))) for i, c in enumerate(cats)]

    xs = np.arange(3, dtype=float)
    bw = 0.33
    dx = bw / 2.0 + 0.025
    jit = np.array([-0.06, 0.0, 0.06])

    fig, ax = plt.subplots(figsize=(4.3, 3.35), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4", zorder=0)

    for i, c in enumerate(cats):
        xr = xs[i] - dx
        xu = xs[i] + dx
        ax.bar(
            xr, ref_means[i], width=bw,
            facecolor="#5B9BD5", edgecolor="#1F4E79", linewidth=0.80, zorder=3,
        )
        ax.bar(
            xu, uni_means[i], width=bw,
            facecolor="#78C2B4", edgecolor="#115E50", linewidth=0.80, zorder=3,
        )
        ax.scatter(
            xr + jit, ref_vals[c], s=18.0,
            facecolor="#FFFFFF", edgecolor="#1F4E79", linewidths=0.75, zorder=5,
        )
        ax.scatter(
            xu + jit, uni_vals[c], s=18.0,
            facecolor="#FFFFFF", edgecolor="#115E50", linewidths=0.75, zorder=5,
        )
        ax.text(
            xr, ref_tops[i] + 0.28, f"{ref_means[i]:.2f}",
            ha="center", va="bottom", fontsize=8.3, color="#000000", zorder=6,
        )
        ax.text(
            xu, uni_tops[i] + 0.28, f"{uni_means[i]:.2f}",
            ha="center", va="bottom", fontsize=8.3, color="#000000", zorder=6,
        )

    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0.0, 11.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(cat_labels, fontsize=9.2)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.set_yticks([1, 3, 5, 7, 9], minor=True)
    ax.tick_params(axis="both", which="major", labelsize=9.0, length=3.8, width=0.80)
    ax.tick_params(axis="y", which="minor", length=2.2, width=0.65)

    ax.set_xlabel("Depth stratum", fontsize=10.0, labelpad=5.0)
    ax.set_ylabel("Mean 95% width, MPIW (m/s)", fontsize=10.0, labelpad=5.0)

    handles = [
        Patch(facecolor="#5B9BD5", edgecolor="#1F4E79", linewidth=0.80, label="35-level refined"),
        Patch(facecolor="#78C2B4", edgecolor="#115E50", linewidth=0.80, label="21-level uniform"),
        Line2D(
            [0], [0], color="none", marker="o", markersize=5.0,
            markerfacecolor="#FFFFFF", markeredgecolor="#333333", markeredgewidth=0.80,
            label="Individual scenes",
        ),
    ]
    leg = ax.legend(
        handles=handles, loc="upper right", frameon=True, fancybox=False,
        facecolor="#FFFFFF", edgecolor="#333333", framealpha=1.0,
        fontsize=8.0, handlelength=1.5, borderpad=0.40, labelspacing=0.32,
    )
    leg.get_frame().set_linewidth(0.70)

    out_path = os.path.join(BASE_DIR, "panel_a.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    main()
