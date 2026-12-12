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
    summary = []
    with open(os.path.join(BASE_DIR, "ensemble_vs_um_summary.csv"), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            summary.append({
                "band": int(r["band"]),
                "label": r["band_label"].replace("-", "\u2013"),
                "um_mean": float(r["um_mean"]),
                "ens_mean": float(r["ens_mean"]),
                "ratio": float(r["ratio"]),
                "um_pts": [],
                "ens_pts": [],
            })
    by_band = {b["band"]: b for b in summary}
    scenes = []
    with open(os.path.join(BASE_DIR, "ensemble_vs_um_scenes.csv"), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            scenes.append((int(r["sid"]), int(r["band"]), float(r["um_table_mean"]), float(r["std_ens_mean"])))
    scenes.sort(key=lambda t: (t[1], t[0]))
    for _, band, um_v, ens_v in scenes:
        by_band[band]["um_pts"].append(um_v)
        by_band[band]["ens_pts"].append(ens_v)
    return summary


def main():
    bands = load_data()
    bh = 0.32
    off = 0.18

    fig, ax = plt.subplots(figsize=(4.45, 3.45), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4", zorder=0)

    for info in bands:
        b = float(info["band"])
        ax.barh(
            b - off, info["um_mean"], height=bh,
            facecolor="#D95F59", edgecolor="#8E1B1A", linewidth=0.75, zorder=3,
        )
        ax.barh(
            b + off, info["ens_mean"], height=bh,
            facecolor="#5B9BD5", edgecolor="#1F4E79", linewidth=0.75, zorder=3,
        )
        n_sc = len(info["um_pts"])
        jit = np.linspace(-0.07, 0.07, n_sc) if n_sc > 1 else np.array([0.0])
        ax.scatter(
            info["um_pts"], np.full(n_sc, b - off) + jit, s=13.0,
            facecolor="#FFFFFF", edgecolor="#8E1B1A", linewidths=0.65, zorder=4.5,
        )
        ax.scatter(
            info["ens_pts"], np.full(n_sc, b + off) + jit, s=13.0,
            facecolor="#FFFFFF", edgecolor="#1F4E79", linewidths=0.65, zorder=4.5,
        )
        ax.text(
            1.525, b, f"{info['ratio']:.2f}\u00d7",
            ha="right", va="center", fontsize=8.3,
            fontweight="bold" if info["band"] == 5 else "normal",
            color="#000000", zorder=5,
        )

    ax.text(
        1.525, -0.55, r"SD / $u_{\mathrm{m}}$",
        ha="right", va="center", fontsize=8.2, fontweight="bold", color="#000000", zorder=5,
    )

    ax.set_xlim(0.0, 1.56)
    ax.set_ylim(5.60, -0.84)
    ax.set_xticks([0.0, 0.3, 0.6, 0.9, 1.2])
    ax.set_xticklabels(["0.0", "0.3", "0.6", "0.9", "1.2"])
    ax.set_xticks([0.15, 0.45, 0.75, 1.05, 1.35], minor=True)
    ax.set_yticks([b["band"] for b in bands])
    ax.set_yticklabels([b["label"] for b in bands])
    ax.tick_params(axis="both", which="major", labelsize=9.0, length=3.8, width=0.80)
    ax.tick_params(axis="x", which="minor", length=2.2, width=0.65)

    ax.set_xlabel("Uncertainty / ensemble SD (m/s)", fontsize=10.0, labelpad=5.0)
    ax.set_ylabel("Depth band (m)", fontsize=10.0, labelpad=5.0)

    handles = [
        Patch(facecolor="#D95F59", edgecolor="#8E1B1A", linewidth=0.75, label=r"ISO 5725 $u_{\mathrm{m}}$"),
        Patch(facecolor="#5B9BD5", edgecolor="#1F4E79", linewidth=0.75, label="5-member Ens. SD"),
        Line2D(
            [0], [0], color="none", marker="o", markersize=4.8,
            markerfacecolor="#FFFFFF", markeredgecolor="#333333", markeredgewidth=0.75,
            label="Test scenes (dots)",
        ),
    ]
    leg = ax.legend(
        handles=handles, loc="lower right", bbox_to_anchor=(0.86, 0.02),
        frameon=True, fancybox=False, facecolor="#FFFFFF", edgecolor="#333333",
        framealpha=1.0, fontsize=7.9, handlelength=1.5, borderpad=0.40, labelspacing=0.32,
    )
    leg.get_frame().set_linewidth(0.70)

    out_path = os.path.join(BASE_DIR, "panel_d.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    main()
