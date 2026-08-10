"""
Figure S8: SOC vs climate variables (MAT and MAP).
Clean typography, mathtext-safe units, and improved annotation placement.
"""
from __future__ import annotations

from pathlib import Path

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
        "legend.fontsize": 9.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# Load data
pred_path = BASE / "model_artifacts" / "final_modeling_data.csv"
df = pd.read_csv(pred_path, low_memory=False)

print("Drawing SOC vs climate variables...")
print(f"  n = {len(df)}")

# Drop missing values for each panel
mat_df = df[["MAT", "soc_0_30cm_mg_ha"]].dropna().copy()
map_df = df[["MAP", "soc_0_30cm_mg_ha"]].dropna().copy()

corr_mat = stats.pearsonr(mat_df["MAT"], mat_df["soc_0_30cm_mg_ha"])
corr_map = stats.pearsonr(map_df["MAP"], map_df["soc_0_30cm_mg_ha"])

print(f"  MAT vs SOC: r={corr_mat[0]:.3f}, p={corr_mat[1]:.2e}")
print(f"  MAP vs SOC: r={corr_map[0]:.3f}, p={corr_map[1]:.2e}")

fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))
fig.subplots_adjust(wspace=0.18)

color_main = "#2C5F8D"
color_line = "#D62728"

# Common annotation box style
boxprops = dict(
    boxstyle="round,pad=0.38",
    facecolor="white",
    edgecolor="#b0b0b0",
    alpha=0.95,
    linewidth=0.9,
)

# ---------- Panel A: SOC vs MAT ----------
ax1 = axes[0]
ax1.scatter(
    mat_df["MAT"],
    mat_df["soc_0_30cm_mg_ha"],
    c=color_main,
    alpha=0.38,
    s=18,
    edgecolors="none",
    rasterized=True,
    zorder=2,
)

slope, intercept, r_value, p_value, std_err = stats.linregress(mat_df["MAT"], mat_df["soc_0_30cm_mg_ha"])
x_line = np.array([mat_df["MAT"].min(), mat_df["MAT"].max()])
y_line = slope * x_line + intercept
ax1.plot(x_line, y_line, "-", color=color_line, linewidth=2.0, zorder=3)

ax1.set_xlabel(r"Mean Annual Temperature (°C)", fontweight="bold")
ax1.set_ylabel(r"SOC stock (Mg C ha$^{-1}$)", fontweight="bold")

# Put the annotation box in the upper-right corner.
textstr = (
    f"$r$ = {corr_mat[0]:.3f}\n"
    + ("$p$ < 0.001" if corr_mat[1] < 0.001 else f"$p$ = {corr_mat[1]:.3f}")
    + f"\n$n$ = {len(mat_df):,}"
)
ax1.text(
    0.96,
    0.96,
    textstr,
    transform=ax1.transAxes,
    fontsize=9.5,
    va="top",
    ha="right",
    bbox=boxprops,
    color="#222222",
    zorder=10,
)

ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.spines["left"].set_linewidth(1.1)
ax1.spines["bottom"].set_linewidth(1.1)
ax1.tick_params(direction="out", length=4, width=0.9)
ax1.grid(alpha=0.18, linestyle=":", linewidth=0.6)

# ---------- Panel B: SOC vs MAP ----------
ax2 = axes[1]
ax2.scatter(
    map_df["MAP"],
    map_df["soc_0_30cm_mg_ha"],
    c=color_main,
    alpha=0.38,
    s=18,
    edgecolors="none",
    rasterized=True,
    zorder=2,
)

slope2, intercept2, r_value2, p_value2, std_err2 = stats.linregress(map_df["MAP"], map_df["soc_0_30cm_mg_ha"])
x_line2 = np.array([map_df["MAP"].min(), map_df["MAP"].max()])
y_line2 = slope2 * x_line2 + intercept2
ax2.plot(x_line2, y_line2, "-", color=color_line, linewidth=2.0, zorder=3)

ax2.set_xlabel(r"Mean Annual Precipitation (mm)", fontweight="bold")
ax2.set_ylabel(r"SOC stock (Mg C ha$^{-1}$)", fontweight="bold")

textstr2 = (
    f"$r$ = {corr_map[0]:.3f}\n"
    + ("$p$ < 0.001" if corr_map[1] < 0.001 else f"$p$ = {corr_map[1]:.3f}")
    + f"\n$n$ = {len(map_df):,}"
)
# Put in the upper-right corner.
ax2.text(
    0.96,
    0.96,
    textstr2,
    transform=ax2.transAxes,
    fontsize=9.5,
    va="top",
    ha="right",
    bbox=boxprops,
    color="#222222",
    zorder=10,
)

ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.spines["left"].set_linewidth(1.1)
ax2.spines["bottom"].set_linewidth(1.1)
ax2.tick_params(direction="out", length=4, width=0.9)
ax2.grid(alpha=0.18, linestyle=":", linewidth=0.6)

fig.tight_layout(pad=0.8)

out_png = OUT / "S8_soc_vs_climate.png"
out_pdf = OUT / "S8_soc_vs_climate.pdf"
fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
fig.savefig(out_pdf, bbox_inches="tight", facecolor="white", edgecolor="none")
plt.close(fig)

print(f"Saved: {out_png}")
print(f"Saved: {out_pdf}")
print(f"MAT r={corr_mat[0]:.3f}, p={corr_mat[1]:.2e}")
print(f"MAP r={corr_map[0]:.3f}, p={corr_map[1]:.2e}")
