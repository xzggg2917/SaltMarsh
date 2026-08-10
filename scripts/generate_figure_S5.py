"""
Figure S5: Predicted vs observed SOC (RF model performance).
Nature-like clean style: light type, soft points, restrained lines.
"""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "figures_combined"
OUT.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
        "mathtext.fontset": "dejavusans",
        "font.size": 10.5,
        "axes.labelsize": 11.5,
        "axes.titlesize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "axes.linewidth": 0.9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

pred_path = BASE / "model_artifacts" / "final_predictions.csv"
metrics_path = BASE / "model_artifacts" / "final_metrics.json"
predictions = pd.read_csv(pred_path)
with open(metrics_path, "r", encoding="utf-8") as f:
    metrics = json.load(f)

r2 = float(metrics["r2_test"])
rmse = float(metrics["rmse_test"])
mae = float(metrics["mae_test"])
n = int(metrics["n_test"])

y_true = predictions["true"].to_numpy(dtype=float)
y_pred = predictions["predicted"].to_numpy(dtype=float)

print(f"Drawing S5 (Nature-like)...")
print(f"  n={n}, R2={r2:.3f}, RMSE={rmse:.2f}, MAE={mae:.2f}")

fig, ax = plt.subplots(figsize=(5.8, 5.6))

# Soft Nature-like palette
color_pts = "#5b8db8"
color_one = "#c44e52"   # muted red 1:1
color_fit = "#2f5f8a"   # deep blue fit

ax.scatter(
    y_true,
    y_pred,
    c=color_pts,
    alpha=0.38,
    s=22,
    edgecolors="none",
    zorder=3,
    rasterized=True,
)

max_val = max(float(np.nanmax(y_true)), float(np.nanmax(y_pred)))
min_val = min(float(np.nanmin(y_true)), float(np.nanmin(y_pred)))
lo = max(0.0, min_val * 0.90)
hi = max_val * 1.04
plot_range = np.array([lo, hi])

ax.plot(
    plot_range,
    plot_range,
    linestyle=(0, (4, 2.5)),
    color=color_one,
    linewidth=1.45,
    label="1:1 line",
    zorder=1,
)

slope, intercept, r_value, p_value, std_err = stats.linregress(y_true, y_pred)
fit_line = slope * plot_range + intercept
ax.plot(
    plot_range,
    fit_line,
    "-",
    color=color_fit,
    linewidth=1.55,
    label=rf"Fitted ($y={slope:.2f}x{intercept:+.1f}$)",
    zorder=2,
)

ax.set_xlim(plot_range)
ax.set_ylim(plot_range)
ax.set_xlabel(r"Observed SOC stock (Mg C ha$^{-1}$)", color="#222222")
ax.set_ylabel(r"Predicted SOC stock (Mg C ha$^{-1}$)", color="#222222")

ax.tick_params(direction="out", length=3.8, width=0.8, colors="#333333", pad=3)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#555555")
    ax.spines[side].set_linewidth(0.9)

# Compact metrics card (top-left)
textstr = (
    f"$n$ = {n:,}\n"
    f"$R^{{2}}$ = {r2:.3f}\n"
    f"RMSE = {rmse:.1f}\n"
    f"MAE = {mae:.1f}"
)
ax.text(
    0.035,
    0.965,
    textstr,
    transform=ax.transAxes,
    fontsize=9.5,
    va="top",
    ha="left",
    linespacing=1.55,
    color="#222222",
    bbox=dict(
        boxstyle="round,pad=0.42",
        facecolor="white",
        edgecolor="#c8c8c8",
        linewidth=0.7,
        alpha=0.92,
    ),
    zorder=10,
)
# Units as a quiet note under the card numbers (cleaner than repeating ha-1 every line)
ax.text(
    0.035,
    0.72,
    r"units: Mg C ha$^{-1}$",
    transform=ax.transAxes,
    fontsize=7.8,
    va="top",
    ha="left",
    color="#777777",
    zorder=10,
)

leg = ax.legend(
    loc="lower right",
    frameon=True,
    fancybox=False,
    edgecolor="#d0d0d0",
    framealpha=0.94,
    borderpad=0.45,
    handlelength=2.2,
    labelspacing=0.45,
)
leg.get_frame().set_linewidth(0.7)

ax.grid(True, which="major", linestyle=":", linewidth=0.5, alpha=0.28, color="#777777")
ax.set_axisbelow(True)
ax.set_aspect("equal", adjustable="box")

# Slightly more breathing room without excess whitespace
fig.tight_layout(pad=0.45)

out_png = OUT / "S5_prediction_vs_observed.png"
out_pdf = OUT / "S5_prediction_vs_observed.pdf"
fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none", pad_inches=0.08)
fig.savefig(out_pdf, bbox_inches="tight", facecolor="white", edgecolor="none", pad_inches=0.08)
plt.close(fig)

print(f"Saved: {out_png}")
print(f"Saved: {out_pdf}")
print(f"Regression: y = {slope:.3f}x + {intercept:.2f}")
