import csv
import os
import matplotlib
matplotlib.use("Agg")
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

LABEL_MAP = {
    "full": "Full (1.96)",
    "full_conformal": "Full (1.89)",
    "no_obs": "No obs.",
    "no_meanet": r"No $m_{\theta}$",
    "async_bin": "3D bin",
}


def load_data():
    rows = []
    path = os.path.join(BASE_DIR, "ablation_rmse_ur.csv")
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "config": r["config"],
                "label": LABEL_MAP.get(r["config"], r["label"]),
                "rmse": float(r["rmse"]),
                "u_r": float(r["u_r"]),
            })
    return rows


def main():
    rows = load_data()
    xs = np.arange(len(rows), dtype=float)
    bw = 0.34
    dx = bw / 2.0 + 0.02

    fig, ax = plt.subplots(figsize=(4.3, 3.35), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle=(0, (3, 3)), linewidth=0.55, color="#D4D4D4", zorder=0)

    rmse_vals = [r["rmse"] for r in rows]
    ur_vals = [r["u_r"] for r in rows]

    ax.bar(
        xs - dx, rmse_vals, width=bw,
        facecolor="#5B9BD5", edgecolor="#1F4E79", linewidth=0.80,
        label="RMSE", zorder=3,
    )
    ax.bar(
        xs + dx, ur_vals, width=bw,
        facecolor="#D95F59", edgecolor="#8E1B1A", linewidth=0.80,
        label=r"Residual $u_{\mathrm{r}}$", zorder=3,
    )

    for i, r in enumerate(rows):
        ax.text(
            xs[i] - dx, r["rmse"] + 0.055, f"{r['rmse']:.2f}",
            ha="center", va="bottom", fontsize=8.0,
            fontweight="bold" if r["config"] == "no_meanet" else "normal",
            color="#1F5AA6" if r["config"] == "no_meanet" else "#000000",
        )
        ax.text(
            xs[i] + dx, r["u_r"] + 0.055, f"{r['u_r']:.2f}",
            ha="center", va="bottom", fontsize=8.0,
            fontweight="bold" if r["config"] == "no_obs" else "normal",
            color="#C82423" if r["config"] == "no_obs" else "#000000",
        )

    ax.set_xlim(-0.58, 4.58)
    ax.set_ylim(0.0, 3.05)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in rows], fontsize=9.0)
    ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax.set_yticks([0.25, 0.75, 1.25, 1.75, 2.25, 2.75], minor=True)
    ax.tick_params(axis="both", which="major", labelsize=9.0, length=3.8, width=0.80)
    ax.tick_params(axis="y", which="minor", length=2.2, width=0.65)

    ax.set_xlabel("Ablation configuration", fontsize=10.0, labelpad=5.0)
    ax.set_ylabel(r"RMSE / residual $u_{\mathrm{r}}$ (m/s)", fontsize=10.0, labelpad=5.0)

    leg = ax.legend(
        loc="upper left", ncol=2, frameon=True, fancybox=False,
        facecolor="#FFFFFF", edgecolor="#333333", framealpha=1.0,
        fontsize=8.5, handlelength=1.6, columnspacing=1.2, borderpad=0.45,
    )
    leg.get_frame().set_linewidth(0.70)

    out_path = os.path.join(BASE_DIR, "panel_a.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    main()
