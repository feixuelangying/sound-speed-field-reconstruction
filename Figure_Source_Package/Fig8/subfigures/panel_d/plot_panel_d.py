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
    path = os.path.join(BASE_DIR, "seasonal_subregional_robustness.csv")
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "subset": r["subset"],
                "label": r["label"],
                "group": r["group"],
                "x_pos": float(r["x_pos"]),
                "rmse": float(r["rmse"]),
                "cover": float(r["cover"]),
            })
    return rows


def main():
    rows = load_data()
    xs = np.array([r["x_pos"] for r in rows], dtype=float)
    covs = np.array([r["cover"] for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(4.6, 3.35), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4", zorder=0)
    ax.axvline(3.65, color="#888888", linestyle=(0, (4, 3)), linewidth=0.80, alpha=0.78, zorder=2)

    for r in rows:
        if r["group"] == "region_marg":
            fc, ec = "#D95F59", "#8E1B1A"
        elif r["group"] == "region_main":
            fc, ec = "#78C2B4", "#115E50"
        else:
            fc, ec = "#5B9BD5", "#1F4E79"
        ax.bar(r["x_pos"], r["rmse"], width=0.52, facecolor=fc, edgecolor=ec, linewidth=0.80, zorder=3)
        ax.text(
            r["x_pos"], r["rmse"] + 0.10, f"{r['rmse']:.2f}",
            ha="center", va="bottom", fontsize=8.0,
            fontweight="bold" if r["group"] == "region_marg" else "normal",
            color="#C82423" if r["group"] == "region_marg" else "#000000",
            zorder=4,
        )

    ax2 = ax.twinx()
    ax2.axhline(0.95, color="#000000", linestyle=(0, (5, 3.5)), linewidth=0.95, alpha=0.88, zorder=4)
    ax2.plot(xs[:4], covs[:4], color="#C82423", linewidth=1.45, zorder=5)
    ax2.plot(xs[4:], covs[4:], color="#C82423", linewidth=1.45, linestyle="--", zorder=5)
    ax2.scatter(
        xs, covs, marker="o", s=36,
        facecolor="#D95F59", edgecolor="#8E1B1A", linewidths=0.95, zorder=6,
    )

    for r in rows:
        key = r["subset"]
        dx = 0.0
        if key in ("season1", "season2"):
            dy, va = -0.013, "top"
        elif key == "region0":
            dx, dy, va = 0.14, 0.012, "bottom"
        else:
            dy, va = 0.012, "bottom"
        ax2.text(
            r["x_pos"] + dx, r["cover"] + dy, f"{r['cover']:.3f}",
            ha="center", va=va, fontsize=8.0,
            fontweight="bold" if key == "region0" else "normal",
            color="#C82423", zorder=7,
        )

    ax.set_xlim(-0.60, 5.95)
    ax.set_ylim(0.0, 4.8)
    ax2.set_ylim(0.70, 1.03)

    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in rows], fontsize=9.0)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_yticks([0.5, 1.5, 2.5, 3.5, 4.5], minor=True)
    ax.tick_params(axis="both", which="major", labelsize=9.0, length=3.8, width=0.80)
    ax.tick_params(axis="y", which="minor", length=2.2, width=0.65)

    ax2.set_yticks([0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax2.set_yticklabels(["0.75", "0.80", "0.85", "0.90", "0.95", "1.00"])
    ax2.tick_params(axis="y", which="major", labelsize=9.0, length=3.8, width=0.80, colors="#C82423")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#000000")
        spine.set_linewidth(0.85)

    ax.set_xlabel("Season / sub-region subset", fontsize=10.0, labelpad=5.0)
    ax.set_ylabel("RMSE (m/s)", fontsize=10.0, labelpad=5.0)
    ax2.set_ylabel("Empirical 95% coverage", fontsize=10.0, color="#C82423", labelpad=6.0)

    handles = [
        Patch(facecolor="#5B9BD5", edgecolor="#1F4E79", linewidth=0.80, label="Season RMSE"),
        Patch(facecolor="#78C2B4", edgecolor="#115E50", linewidth=0.80, label="Region RMSE"),
        Line2D(
            [0], [0], color="#C82423", linewidth=1.40, marker="o", markersize=5.4,
            markerfacecolor="#D95F59", markeredgecolor="#8E1B1A", markeredgewidth=0.85,
            label="95% ECP",
        ),
        Line2D([0], [0], color="#000000", linewidth=1.0, linestyle=(0, (4.5, 3)), label="0.95 nominal"),
    ]
    leg = ax2.legend(
        handles=handles, loc="center left", bbox_to_anchor=(0.02, 0.56), ncol=2,
        frameon=True, fancybox=False, facecolor="#FFFFFF", edgecolor="#333333",
        framealpha=1.0, fontsize=7.6, handlelength=1.6, columnspacing=0.9,
        handletextpad=0.45, borderpad=0.38, labelspacing=0.30,
    )
    leg.get_frame().set_linewidth(0.70)

    out_path = os.path.join(BASE_DIR, "panel_d.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    main()
