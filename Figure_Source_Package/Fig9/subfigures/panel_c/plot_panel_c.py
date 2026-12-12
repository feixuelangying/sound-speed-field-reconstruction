import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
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
    z, r_hat, u_c, lo95, hi95 = [], [], [], [], []
    path = os.path.join(BASE_DIR, "scene4_station_profile.csv")
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            z.append(float(r["z"]))
            r_hat.append(float(r["r_hat"]))
            u_c.append(float(r["u_c"]))
            lo95.append(float(r["interval_95_lo"]))
            hi95.append(float(r["interval_95_hi"]))
    return (
        np.array(z),
        np.array(r_hat),
        np.array(u_c),
        np.array(lo95),
        np.array(hi95),
    )


def main():
    z, r_hat, u_c, lo95, hi95 = load_data()
    lo1 = r_hat - u_c
    hi1 = r_hat + u_c

    fig, ax = plt.subplots(figsize=(3.55, 3.85), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_axisbelow(True)
    ax.grid(True, linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4", zorder=0)

    ax.axvline(0.0, color="#000000", linestyle=(0, (5, 3.5)), linewidth=0.95, alpha=0.88, zorder=2.5)

    ax.fill_betweenx(z, lo95, hi95, facecolor=to_rgba("#6CA6DA", 0.24), edgecolor="none", zorder=2)
    ax.plot(lo95, z, color="#1F5AA6", linewidth=0.85, alpha=0.80, zorder=3)
    ax.plot(hi95, z, color="#1F5AA6", linewidth=0.85, alpha=0.80, zorder=3)
    ax.fill_betweenx(z, lo1, hi1, facecolor=to_rgba("#6CA6DA", 0.48), edgecolor="none", zorder=3.2)

    ax.plot(r_hat, z, color="#1F5AA6", linewidth=1.65, zorder=4.5)
    ax.scatter(
        r_hat, z, s=18.0, facecolor="#FFFFFF", edgecolor="#1F5AA6",
        linewidths=0.85, zorder=5.0,
    )

    idx_pk = int(np.argmin(r_hat))
    ax.scatter(
        [r_hat[idx_pk]], [z[idx_pk]], s=46.0,
        facecolor="#C82423", edgecolor="#FFFFFF", linewidths=1.0, zorder=6.0,
    )
    ax.plot(
        [r_hat[idx_pk] + 0.65, 0.45], [z[idx_pk], z[idx_pk]],
        color="#C82423", linestyle=(0, (4, 2.5)), linewidth=0.80, zorder=5.5,
    )
    ax.text(
        0.75, z[idx_pk], f"\u2212{abs(r_hat[idx_pk]):.2f} m/s",
        ha="left", va="center", fontsize=8.3, color="#C82423",
        bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.85, "pad": 0.6},
        zorder=6.2,
    )

    ax.set_xlim(-11.0, 7.0)
    ax.set_ylim(1800.0, 0.0)
    ax.set_xticks([-10.0, -5.0, 0.0, 5.0])
    ax.set_xticklabels(["\u221210", "\u22125", "0", "5"])
    ax.set_xticks([-7.5, -2.5, 2.5], minor=True)
    ax.set_yticks([0.0, 300.0, 600.0, 900.0, 1200.0, 1500.0, 1800.0])
    ax.set_yticks([150.0, 450.0, 750.0, 1050.0, 1350.0, 1650.0], minor=True)
    ax.tick_params(axis="both", which="major", labelsize=9.2, length=3.8, width=0.80)
    ax.tick_params(axis="both", which="minor", length=2.2, width=0.65)

    ax.set_xlabel(r"Residual $\hat{r}$ (m/s)", fontsize=10.2, labelpad=5.0)
    ax.set_ylabel(r"Depth $z$ (m)", fontsize=10.2, labelpad=5.0)

    handles = [
        Line2D(
            [0], [0], color="#1F5AA6", linewidth=1.50, marker="o", markersize=4.8,
            markerfacecolor="#FFFFFF", markeredgecolor="#1F5AA6", markeredgewidth=0.90,
            label=r"Mean $\hat{r}(z)$",
        ),
        Patch(facecolor="#A8CAE8", edgecolor="#1F5AA6", linewidth=0.75, label=r"$\pm 1\ u_{\mathrm{c}}$"),
        Patch(facecolor="#DCEAF6", edgecolor="#1F5AA6", linewidth=0.75, label=r"95% ($\pm k\,u_{\mathrm{c}}$)"),
        Line2D([0], [0], color="#000000", linewidth=1.0, linestyle=(0, (4.5, 3)), label="Zero residual"),
    ]
    leg = ax.legend(
        handles=handles, loc="lower left", frameon=True, fancybox=False,
        facecolor="#FFFFFF", edgecolor="#333333", framealpha=1.0,
        fontsize=8.0, handlelength=1.7, borderpad=0.40, labelspacing=0.32,
    )
    leg.get_frame().set_linewidth(0.70)

    out_path = os.path.join(BASE_DIR, "panel_c.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    main()
