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

LABEL_MAP = {
    "full": "Full (1.96)",
    "full_conformal": "Full (1.89)",
    "no_obs": "No obs.",
    "no_meanet": r"No $m_{\theta}$",
    "async_bin": "3D bin",
}


def load_data():
    rows = []
    path = os.path.join(BASE_DIR, "ablation_mpiw_ecp.csv")
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "config": r["config"],
                "label": LABEL_MAP.get(r["config"], r["label"]),
                "mpiw": float(r["mpiw"]),
                "cover": float(r["cover"]),
            })
    return rows


def main():
    rows = load_data()
    xs = np.arange(len(rows), dtype=float)
    mpiw_vals = [r["mpiw"] for r in rows]
    cov_vals = [r["cover"] for r in rows]

    fig, ax = plt.subplots(figsize=(4.6, 3.35), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4", zorder=0)

    ax.bar(
        xs, mpiw_vals, width=0.48,
        facecolor="#5B9BD5", edgecolor="#1F4E79", linewidth=0.80, zorder=3,
    )

    for i, r in enumerate(rows):
        ax.text(
            xs[i], r["mpiw"] + 0.28, f"{r['mpiw']:.2f}",
            ha="center", va="bottom", fontsize=8.0, color="#000000", zorder=4,
        )

    ax2 = ax.twinx()
    ax2.axhline(0.95, color="#000000", linestyle=(0, (5, 3.5)), linewidth=0.95, alpha=0.88, zorder=4)
    ax2.plot(xs, cov_vals, color="#C82423", linewidth=1.45, zorder=5)
    ax2.scatter(
        xs, cov_vals, marker="o", s=38,
        facecolor="#D95F59", edgecolor="#8E1B1A", linewidths=0.95, zorder=6,
    )

    for i, r in enumerate(rows):
        if r["config"] == "full_conformal":
            dy, va = -0.015, "top"
        elif r["config"] == "no_meanet":
            dy, va = 0.014, "bottom"
        else:
            dy, va = 0.012, "bottom"
        ax2.text(
            xs[i], r["cover"] + dy, f"{r['cover']:.3f}",
            ha="center", va=va, fontsize=8.0,
            fontweight="bold" if r["config"] == "no_meanet" else "normal",
            color="#C82423", zorder=7,
        )

    ax.set_xlim(-0.58, 4.58)
    ax.set_ylim(0.0, 14.2)
    ax2.set_ylim(0.68, 1.05)

    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in rows], fontsize=9.0)
    ax.set_yticks([0, 2, 4, 6, 8, 10, 12])
    ax.set_yticks([1, 3, 5, 7, 9, 11], minor=True)
    ax.tick_params(axis="both", which="major", labelsize=9.0, length=3.8, width=0.80)
    ax.tick_params(axis="y", which="minor", length=2.2, width=0.65)

    ax2.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax2.set_yticklabels(["0.70", "0.75", "0.80", "0.85", "0.90", "0.95", "1.00"])
    ax2.tick_params(axis="y", which="major", labelsize=9.0, length=3.8, width=0.80, colors="#C82423")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#000000")
        spine.set_linewidth(0.85)

    ax.set_xlabel("Ablation configuration", fontsize=10.0, labelpad=5.0)
    ax.set_ylabel("Mean 95% width, MPIW (m/s)", fontsize=10.0, labelpad=5.0)
    ax2.set_ylabel("Empirical 95% coverage", fontsize=10.0, color="#C82423", labelpad=6.0)

    handles = [
        Patch(facecolor="#5B9BD5", edgecolor="#1F4E79", linewidth=0.80, label="95% MPIW"),
        Line2D(
            [0], [0], color="#C82423", linewidth=1.40, marker="o", markersize=5.8,
            markerfacecolor="#D95F59", markeredgecolor="#8E1B1A", markeredgewidth=0.85,
            label="95% ECP",
        ),
        Line2D([0], [0], color="#000000", linewidth=1.05, linestyle=(0, (4.5, 3)), label="0.95 nominal"),
    ]
    leg = ax2.legend(
        handles=handles, loc="upper center", ncol=3, frameon=True, fancybox=False,
        facecolor="#FFFFFF", edgecolor="#333333", framealpha=1.0,
        fontsize=8.0, handlelength=1.8, columnspacing=1.0, handletextpad=0.5, borderpad=0.40,
    )
    leg.get_frame().set_linewidth(0.70)

    out_path = os.path.join(BASE_DIR, "panel_b.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    main()
