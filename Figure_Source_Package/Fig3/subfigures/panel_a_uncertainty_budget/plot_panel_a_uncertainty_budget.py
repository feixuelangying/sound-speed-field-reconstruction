import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerBase

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.85,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

C_BLUE = "#1F5AA6"
C_BLUE_FILL = "#7FB2E5"
C_RED = "#C82423"
C_TEAL = "#167D6B"
C_ORANGE = "#D96B08"
C_ORANGE_FILL = "#F2AE66"

class WhiskerDotHandle:
    def __init__(self, color, mfc):
        self.color = color
        self.mfc = mfc

class HandlerWhiskerDot(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        yc = ydescent + 0.5 * height
        x0 = xdescent + 0.12 * width
        x1 = xdescent + 0.94 * width
        line = Line2D([x0, x1], [yc, yc], color=orig_handle.color, linewidth=1.1, transform=trans)
        cap = Line2D([x1, x1], [yc - 0.34 * height, yc + 0.34 * height], color=orig_handle.color, linewidth=1.0, transform=trans)
        dot = Line2D(
            [xdescent + 0.24 * width],
            [yc],
            marker="o",
            markersize=4.6,
            markerfacecolor=orig_handle.mfc,
            markeredgecolor=orig_handle.color,
            markeredgewidth=0.85,
            linestyle="none",
            transform=trans,
        )
        return [line, cap, dot]

band_labels = []
ub_min, ub_max, ub_mean, pchip_rmse, urep_rms, urep_p95, uobs = [], [], [], [], [], [], []
with open(os.path.join(BASE_DIR, "uncertainty_budget_by_band.csv"), "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        band_labels.append(r["band_label"])
        ub_min.append(float(r["ub_min_ms"]))
        ub_max.append(float(r["ub_max_ms"]))
        ub_mean.append(float(r["ub_mean_ms"]))
        pchip_rmse.append(float(r["pchip_rmse_ms"]))
        urep_rms.append(float(r["urep_rms_ms"]))
        urep_p95.append(float(r["urep_p95_ms"]))
        uobs.append(float(r["uobs_ms"]))

with open(os.path.join(BASE_DIR, "reference_specs.json"), "r", encoding="utf-8") as f:
    specs = json.load(f)

ys = np.arange(len(band_labels), dtype=float)
lx_min = np.log10(np.array(ub_min))
lx_max = np.log10(np.array(ub_max))
lx_mean = np.log10(np.array(ub_mean))
lx_pchip = np.log10(np.array(pchip_rmse))
lx_r = np.log10(np.array(urep_rms))
lx_p = np.log10(np.array(urep_p95))
lx_uobs = np.log10(np.array(uobs))

fig, ax = plt.subplots(figsize=(4.6, 3.65))
ax.set_axisbelow(True)
ax.grid(True, which="major", linestyle="--", linewidth=0.55, color="#D4D4D4")

ax.axvline(float(np.log10(specs["ctd_spec_ms"])), color=C_TEAL, linewidth=1.1, linestyle=(0, (4.0, 2.8)), alpha=0.95, zorder=1.8)
ax.axvline(float(np.log10(specs["ueq_frozen_ms"])), color="#333333", linewidth=1.05, linestyle=(0, (4.0, 2.8)), alpha=0.90, zorder=1.8)

ax.fill_betweenx(
    ys,
    lx_min,
    lx_max,
    facecolor=to_rgba(C_BLUE_FILL, 0.28),
    edgecolor=to_rgba(C_BLUE, 0.55),
    linewidth=0.75,
    zorder=2,
)
ax.plot(
    lx_mean,
    ys,
    color=C_BLUE,
    linewidth=1.55,
    marker="s",
    markersize=4.8,
    markerfacecolor=C_BLUE_FILL,
    markeredgecolor=C_BLUE,
    markeredgewidth=0.85,
    zorder=3.5,
)

ax.plot(
    lx_pchip,
    ys,
    color=C_RED,
    linewidth=1.45,
    linestyle=(0, (4.5, 2.0)),
    marker="^",
    markersize=5.4,
    markerfacecolor="#FFFFFF",
    markeredgecolor=C_RED,
    markeredgewidth=1.0,
    zorder=4.2,
)

for y, xr, xp in zip(ys, lx_r, lx_p):
    ax.plot([xr, xp], [y + 0.11, y + 0.11], color=C_ORANGE, linewidth=1.05, zorder=4.6)
    ax.plot([xp, xp], [y + 0.01, y + 0.21], color=C_ORANGE, linewidth=0.95, zorder=4.6)
ax.plot(
    lx_r,
    ys,
    color=C_ORANGE,
    linewidth=1.45,
    marker="o",
    markersize=5.0,
    markerfacecolor=C_ORANGE_FILL,
    markeredgecolor=C_ORANGE,
    markeredgewidth=0.9,
    zorder=5.0,
)

ax.plot(
    lx_uobs,
    ys,
    color="#000000",
    linewidth=1.35,
    marker="D",
    markersize=4.6,
    markerfacecolor="#FFFFFF",
    markeredgecolor="#000000",
    markeredgewidth=0.9,
    zorder=5.5,
)

ax.set_xlim(-2.08, 0.68)
ax.set_ylim(5.55, -0.55)
xt_vals = [np.log10(v) for v in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)]
xt_labs = ["0.01", "0.03", "0.1", "0.3", "1", "3"]
xmin_vals = [np.log10(v) for v in (0.02, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 2.0, 4.0)]
ax.set_xticks(xt_vals)
ax.set_xticklabels(xt_labs, fontsize=8.8)
ax.set_xticks(xmin_vals, minor=True)
ax.set_yticks(ys)
ax.set_yticklabels(band_labels, fontsize=8.8)
ax.set_xlabel("Uncertainty magnitude (m/s)", fontsize=9.8, labelpad=4)
ax.set_ylabel("Depth band (m)", fontsize=9.8, labelpad=5)

hycom_handle = (
    Patch(facecolor=to_rgba(C_BLUE_FILL, 0.32), edgecolor="none"),
    Line2D([0], [0], color=C_BLUE, lw=1.4, marker="s", ms=4.5, mfc=C_BLUE_FILL, mec=C_BLUE, mew=0.8),
)
handles = [
    hycom_handle,
    Line2D([0], [0], color=C_RED, lw=1.35, ls=(0, (4.0, 1.8)), marker="^", ms=5.0, mfc="#FFFFFF", mec=C_RED, mew=0.95),
    WhiskerDotHandle(C_ORANGE, C_ORANGE_FILL),
    Line2D([0], [0], color="#000000", lw=1.3, marker="D", ms=4.4, mfc="#FFFFFF", mec="#000000", mew=0.85),
    Line2D([0], [0], color=C_TEAL, lw=1.1, ls=(0, (3.5, 2.2))),
    Line2D([0], [0], color="#333333", lw=1.05, ls=(0, (3.5, 2.2))),
]
labels = [
    "HYCOM $u_{\\mathrm{b}}$ (4 seasons)",
    "PCHIP shape RMSE",
    "$u_{\\mathrm{rep}}$ (RMS–P95)",
    "Argo $u_{\\mathrm{obs}}$ (Type B)",
    f"CTD spec ({specs['ctd_spec_ms']:.3f} m/s)",
    f"$u_{{\\mathrm{{eq}}}}$ ({specs['ueq_frozen_ms']:.3f} m/s)",
]
leg = ax.legend(
    handles,
    labels,
    handler_map={WhiskerDotHandle: HandlerWhiskerDot()},
    loc="lower left",
    bbox_to_anchor=(0.19, 0.04),
    frameon=True,
    facecolor="#FFFFFF",
    edgecolor="#333333",
    framealpha=1.0,
    fancybox=False,
    fontsize=7.6,
    handlelength=2.0,
    handletextpad=0.55,
    borderpad=0.45,
    labelspacing=0.35,
)
leg.get_frame().set_linewidth(0.65)
leg.set_zorder(8)

out_path = os.path.join(BASE_DIR, "panel_a_uncertainty_budget.png")
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
plt.close(fig)
