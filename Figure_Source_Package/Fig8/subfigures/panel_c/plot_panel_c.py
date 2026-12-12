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
    xs, sd_pp = [], []
    path = os.path.join(BASE_DIR, "seed_coverage_sd.csv")
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            xs.append(int(r["n_seeds"]))
            raw = r["cover_std_pp"].strip()
            sd_pp.append(None if raw == "" else float(raw))
    return xs, sd_pp


def main():
    xs, sd_pp = load_data()

    fig, ax = plt.subplots(figsize=(4.35, 3.35), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4", zorder=0)

    ax.axhline(0.30, color="#000000", linestyle=(0, (5, 3.5)), linewidth=0.95, alpha=0.88, zorder=2.5)
    ax.axvline(5.0, color="#C82423", linestyle=(0, (5, 3.5)), linewidth=0.88, alpha=0.78, zorder=2.5)

    for xi, yi in zip(xs, sd_pp):
        if yi is None:
            continue
        is_five = (xi == 5)
        fc = "#D95F59" if is_five else "#5B9BD5"
        ec = "#8E1B1A" if is_five else "#1F4E79"
        ax.bar(xi, yi, width=0.58, facecolor=fc, edgecolor=ec, linewidth=0.80, zorder=3)

    ax.text(1.0, 0.015, "N/A", ha="center", va="bottom", fontsize=8.0, color="#555555", zorder=5)

    for k_seed in (3, 5, 7, 10):
        val = sd_pp[k_seed - 1]
        is_five = (k_seed == 5)
        dy = 0.0035 if k_seed == 7 else 0.011
        ax.text(
            float(k_seed), val + dy, f"{val:.3f}",
            ha="center", va="bottom", fontsize=8.0,
            fontweight="bold" if is_five else "normal",
            color="#C82423" if is_five else "#000000",
            bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 0.4} if is_five else None,
            zorder=6,
        )

    ax.set_xlim(0.4, 10.6)
    ax.set_ylim(0.0, 0.44)
    ax.set_xticks(np.arange(1, 11))
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_yticklabels(["0.0", "0.1", "0.2", "0.3", "0.4"])
    ax.set_yticks([0.05, 0.15, 0.25, 0.35], minor=True)
    ax.tick_params(axis="both", which="major", labelsize=9.0, length=3.8, width=0.80)
    ax.tick_params(axis="y", which="minor", length=2.2, width=0.65)

    ax.set_xlabel("Number of split seeds", fontsize=10.0, labelpad=5.0)
    ax.set_ylabel("Cross-seed coverage SD (pp)", fontsize=10.0, labelpad=5.0)

    val5 = sd_pp[4]
    handles = [
        Patch(facecolor="#5B9BD5", edgecolor="#1F4E79", linewidth=0.80, label="Cross-seed SD"),
        Patch(facecolor="#D95F59", edgecolor="#8E1B1A", linewidth=0.80, label=f"5-seed protocol ({val5:.3f} pp)"),
        Line2D([0], [0], color="#000000", linewidth=1.0, linestyle=(0, (4.5, 3)), label="0.30 pp threshold"),
    ]
    leg = ax.legend(
        handles=handles, loc="upper left", frameon=True, fancybox=False,
        facecolor="#FFFFFF", edgecolor="#333333", framealpha=1.0,
        fontsize=8.2, handlelength=1.8, borderpad=0.42, labelspacing=0.34,
    )
    leg.get_frame().set_linewidth(0.70)

    out_path = os.path.join(BASE_DIR, "panel_c.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    main()
