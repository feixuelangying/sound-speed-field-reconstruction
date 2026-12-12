import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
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
    z, sr, srep, sm = [], [], [], []
    path = os.path.join(BASE_DIR, "scene4_variance_budget.csv")
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            z.append(float(r["z"]))
            sr.append(float(r["ur_share_pct"]))
            srep.append(float(r["urep_share_pct"]))
            sm.append(float(r["um_share_pct"]))
    return np.array(z), np.array(sr), np.array(srep), np.array(sm)


def main():
    z, sr, srep, sm = load_data()
    c0 = np.zeros_like(z)
    c1 = sr
    c2 = c1 + srep
    c3 = c2 + sm
    c4 = np.full_like(z, 100.0)

    fig, ax = plt.subplots(figsize=(3.55, 3.85), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.fill_betweenx(z, c0, c1, facecolor="#6CA6DA", edgecolor="none", zorder=2)
    ax.fill_betweenx(z, c1, c2, facecolor="#F0B97A", edgecolor="none", zorder=2)
    ax.fill_betweenx(z, c2, c3, facecolor="#E18782", edgecolor="none", zorder=2)
    ax.fill_betweenx(z, c3, c4, facecolor="#5D6B7A", edgecolor="none", zorder=2)

    ax.plot(c1, z, color="#FFFFFF", linewidth=1.0, zorder=3.5)
    ax.plot(c2, z, color="#FFFFFF", linewidth=1.0, zorder=3.5)
    ax.plot(c3, z, color="#FFFFFF", linewidth=0.75, zorder=3.5)
    ax.axhline(800.0, color="#000000", linewidth=0.70, linestyle=(0, (3.5, 2.5)), alpha=0.50, zorder=4)

    ax.text(37.0, 460.0, r"$u_{\mathrm{r}}^{2}$", ha="center", va="center", fontsize=9.8, fontweight="bold", zorder=5)
    ax.text(37.0, 560.0, "72\u201379%", ha="center", va="center", fontsize=8.6, zorder=5)

    ax.text(21.0, 1235.0, r"$u_{\mathrm{r}}^{2}$", ha="center", va="center", fontsize=9.5, fontweight="bold", zorder=5)
    ax.text(21.0, 1335.0, "39\u201342%", ha="center", va="center", fontsize=8.4, zorder=5)

    ax.text(64.5, 1235.0, r"$u_{\mathrm{rep}}^{2}$", ha="center", va="center", fontsize=9.5, fontweight="bold", zorder=5)
    ax.text(64.5, 1335.0, "43\u201347%", ha="center", va="center", fontsize=8.4, zorder=5)

    halo = [pe.withStroke(linewidth=2.4, foreground="#FFFFFF")]
    ax.text(87.5, 225.0, r"$u_{\mathrm{m}}^{2}$", ha="center", va="center", fontsize=9.2, fontweight="bold", path_effects=halo, zorder=5)
    ax.text(87.5, 315.0, "19.7%", ha="center", va="center", fontsize=8.2, path_effects=halo, zorder=5)

    ax.plot([89.0, 98.4], [1635.0, 1635.0], color="#000000", linewidth=0.80, zorder=5)
    ax.text(
        87.2, 1635.0, r"$u_{\mathrm{eq}}^{2} \leq 2.9\%$",
        ha="right", va="center", fontsize=8.2, path_effects=halo, zorder=5,
    )

    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(1800.0, 0.0)
    ax.set_xticks([0.0, 25.0, 50.0, 75.0, 100.0])
    ax.set_xticklabels(["0", "25", "50", "75", "100"])
    ax.set_xticks([12.5, 37.5, 62.5, 87.5], minor=True)
    ax.set_yticks([0.0, 300.0, 600.0, 900.0, 1200.0, 1500.0, 1800.0])
    ax.set_yticks([150.0, 450.0, 750.0, 1050.0, 1350.0, 1650.0], minor=True)
    ax.tick_params(axis="both", which="major", labelsize=9.2, length=3.8, width=0.80)
    ax.tick_params(axis="both", which="minor", length=2.2, width=0.65)

    ax.set_xlabel(r"Variance share of $u_{\mathrm{c}}^{2}$ (%)", fontsize=10.2, labelpad=5.0)
    ax.set_ylabel(r"Depth $z$ (m)", fontsize=10.2, labelpad=5.0)

    out_path = os.path.join(BASE_DIR, "panel_d.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    main()
