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
    rows = []
    path = os.path.join(BASE_DIR, "um_scaling.csv")
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "config": r["config"],
                "label": r["label"].replace("x", "\u00d7"),
                "cover": float(r["cover"]),
                "mpiw": float(r["mpiw"]),
                "u_r": float(r["u_r"]),
            })
    return rows


def main():
    rows = load_data()
    xs = np.arange(len(rows), dtype=float)
    ys_ecp = np.array([r["cover"] for r in rows], dtype=float)
    ys_mpiw = np.array([r["mpiw"] for r in rows], dtype=float)
    ys_ur = np.array([r["u_r"] for r in rows], dtype=float)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(4.35, 3.65), sharex=True, facecolor="#FFFFFF",
        gridspec_kw={"hspace": 0.14},
    )

    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.set_axisbelow(True)
        ax.grid(True, linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4", zorder=0)
        ax.axvline(2.0, color="#666666", linestyle=(0, (4, 3)), linewidth=0.80, alpha=0.72, zorder=2)

    ax1.axhline(0.95, color="#000000", linestyle=(0, (5, 3.5)), linewidth=0.95, alpha=0.88, zorder=2.5)
    ax1.plot(xs, ys_ecp, color="#C82423", linewidth=1.55, zorder=4)
    ax1.scatter(
        xs, ys_ecp, marker="o", s=34,
        facecolor="#D95F59", edgecolor="#8E1B1A", linewidths=0.95, zorder=5,
    )
    ax1.scatter(
        [xs[2]], [ys_ecp[2]], marker="o", s=74,
        facecolor="none", edgecolor="#8E1B1A", linewidths=1.05, zorder=4.8,
    )

    ecp_offsets = [
        (0.0, -0.0085, "center", "top"),
        (0.04, -0.0085, "center", "top"),
        (0.04, 0.0075, "center", "bottom"),
        (-0.08, 0.0065, "right", "bottom"),
        (-0.15, -0.0025, "right", "center"),
    ]
    for i, r in enumerate(rows):
        dx, dy, ha, va = ecp_offsets[i]
        ax1.text(
            xs[i] + dx, r["cover"] + dy, f"{r['cover']:.3f}",
            ha=ha, va=va, fontsize=8.0,
            fontweight="bold" if i == 2 else "normal",
            color="#C82423", zorder=6,
        )

    ax1.set_xlim(-0.42, 4.42)
    ax1.set_ylim(0.923, 1.004)
    ax1.set_yticks([0.94, 0.96, 0.98, 1.00])
    ax1.set_yticklabels(["0.94", "0.96", "0.98", "1.00"])
    ax1.set_yticks([0.95, 0.97, 0.99], minor=True)
    ax1.tick_params(axis="both", which="major", labelsize=8.8, length=3.6, width=0.80)
    ax1.tick_params(axis="y", which="minor", length=2.0, width=0.65)
    ax1.set_ylabel("95% ECP", fontsize=9.8, labelpad=5.5)

    h1 = [
        Line2D(
            [0], [0], color="#C82423", linewidth=1.45, marker="o", markersize=5.2,
            markerfacecolor="#D95F59", markeredgecolor="#8E1B1A", markeredgewidth=0.85,
            label="95% ECP",
        ),
        Line2D([0], [0], color="#000000", linewidth=1.0, linestyle=(0, (4.5, 3)), label="0.95 nominal"),
    ]
    leg1 = ax1.legend(
        handles=h1, loc="upper left", frameon=True, fancybox=False,
        facecolor="#FFFFFF", edgecolor="#333333", framealpha=1.0,
        fontsize=8.0, handlelength=1.9, borderpad=0.38, labelspacing=0.30,
    )
    leg1.get_frame().set_linewidth(0.70)

    ax2.plot(xs, ys_mpiw, color="#1F5AA6", linewidth=1.55, zorder=4)
    ax2.scatter(
        xs, ys_mpiw, marker="s", s=30,
        facecolor="#5B9BD5", edgecolor="#1F4E79", linewidths=0.90, zorder=5,
    )
    ax2.plot(xs, ys_ur, color="#167D6B", linewidth=1.45, linestyle="--", zorder=4)
    ax2.scatter(
        xs, ys_ur, marker="D", s=28,
        facecolor="#FFFFFF", edgecolor="#115E50", linewidths=0.95, zorder=5,
    )

    mpiw_offsets = [
        (0.0, 0.85, "center", "bottom"),
        (0.0, 0.85, "center", "bottom"),
        (0.10, 0.85, "left", "bottom"),
        (-0.10, 0.85, "right", "bottom"),
        (-0.18, -0.35, "right", "center"),
    ]
    for i, r in enumerate(rows):
        dx, dy, ha, va = mpiw_offsets[i]
        ax2.text(
            xs[i] + dx, r["mpiw"] + dy, f"{r['mpiw']:.2f}",
            ha=ha, va=va, fontsize=8.0,
            fontweight="bold" if i == 2 else "normal",
            color="#1F5AA6", zorder=6,
        )

    ax2.text(
        2.0, ys_ur[2] + 1.05,
        rf"$u_{{\mathrm{{r}}}} = {ys_ur[2]:.3f}\ \mathrm{{m/s}}$ (invariant)",
        ha="center", va="bottom", fontsize=8.0, color="#167D6B", zorder=6,
    )

    ax2.set_ylim(0.0, 13.6)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([r["label"] for r in rows], fontsize=9.0)
    ax2.set_yticks([0, 4, 8, 12])
    ax2.set_yticks([2, 6, 10], minor=True)
    ax2.tick_params(axis="both", which="major", labelsize=8.8, length=3.6, width=0.80)
    ax2.tick_params(axis="y", which="minor", length=2.0, width=0.65)
    ax2.set_xlabel(r"Model-error scale factor on $u_{\mathrm{m}}$", fontsize=9.8, labelpad=5.0)
    ax2.set_ylabel(r"Width / $u_{\mathrm{r}}$ (m/s)", fontsize=9.8, labelpad=5.5)

    h2 = [
        Line2D(
            [0], [0], color="#1F5AA6", linewidth=1.45, marker="s", markersize=5.0,
            markerfacecolor="#5B9BD5", markeredgecolor="#1F4E79", markeredgewidth=0.85,
            label="95% MPIW",
        ),
        Line2D(
            [0], [0], color="#167D6B", linewidth=1.40, linestyle="--", marker="D", markersize=4.8,
            markerfacecolor="#FFFFFF", markeredgecolor="#115E50", markeredgewidth=0.90,
            label=r"Residual $u_{\mathrm{r}}$",
        ),
    ]
    leg2 = ax2.legend(
        handles=h2, loc="upper left", frameon=True, fancybox=False,
        facecolor="#FFFFFF", edgecolor="#333333", framealpha=1.0,
        fontsize=8.0, handlelength=1.9, borderpad=0.38, labelspacing=0.30,
    )
    leg2.get_frame().set_linewidth(0.70)

    out_path = os.path.join(BASE_DIR, "panel_c.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    main()
