"""
Figure S7: SOC by latitude band.
Clean typography and mathtext-safe units.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "figures_combined"
OUT.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
        "mathtext.fontset": "dejavusans",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10,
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

print("Binning SOC by latitude...")

# Latitude bands — use mathtext for degree signs to avoid font/encoding mojibake
lat_bins = [
    (-90, -60, r"Antarctic" + "\n" + r"($< -60^{\circ}$)"),
    (-60, -30, r"Southern" + "\n" + r"($-60^{\circ}$ to $-30^{\circ}$)"),
    (-30, 0, r"Southern subtropical" + "\n" + r"($-30^{\circ}$ to $0^{\circ}$)"),
    (0, 30, r"Northern subtropical" + "\n" + r"($0^{\circ}$ to $30^{\circ}$)"),
    (30, 60, r"Northern" + "\n" + r"($30^{\circ}$ to $60^{\circ}$)"),
    (60, 90, r"Arctic" + "\n" + r"($> 60^{\circ}$)"),
]

results = []
for min_lat, max_lat, label in lat_bins:
    subset = df[(df["latitude"] >= min_lat) & (df["latitude"] < max_lat)]
    if len(subset) > 0:
        results.append(
            {
                "label": label,
                "mean": subset["soc_0_30cm_mg_ha"].mean(),
                "std": subset["soc_0_30cm_mg_ha"].std(),
                "median": subset["soc_0_30cm_mg_ha"].median(),
                "n": len(subset),
                "min_lat": min_lat,
                "max_lat": max_lat,
            }
        )

stats_df = pd.DataFrame(results)
print(stats_df)

fig, ax = plt.subplots(figsize=(10.2, 6.1))

color_bar = "#4C90C0"
color_error = "#2C5F8D"

x_pos = np.arange(len(stats_df))
bars = ax.bar(
    x_pos,
    stats_df["mean"],
    yerr=stats_df["std"],
    color=color_bar,
    edgecolor=color_error,
    linewidth=1.4,
    alpha=0.82,
    capsize=5,
    error_kw={"linewidth": 1.8, "ecolor": color_error},
)

ax.set_xticks(x_pos)
ax.set_xticklabels(stats_df["label"], rotation=0, ha="center")
ax.set_ylabel(r"SOC stock (Mg C ha$^{-1}$)", fontweight="bold")
ax.set_ylim(0, float((stats_df["mean"] + stats_df["std"]).max()) * 1.18)

for i, (_, row) in enumerate(stats_df.iterrows()):
    ax.text(
        i,
        row["mean"] + row["std"] + 3,
        f"{row['mean']:.1f}",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        color=color_error,
    )
    ax.text(
        i,
        3,
        f"n={row['n']}",
        ha="center",
        va="bottom",
        fontsize=9.5,
        color="white",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=color_error, alpha=0.92, edgecolor="#274b6d", linewidth=0.8),
    )

total_n = int(stats_df["n"].sum())
ax.text(
    0.02,
    0.98,
    f"Total n = {total_n:,}",
    transform=ax.transAxes,
    fontsize=11.5,
    fontweight="bold",
    va="top",
    ha="left",
    bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#9a9a9a", alpha=0.95, linewidth=1.2),
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_linewidth(1.2)
ax.spines["bottom"].set_linewidth(1.2)
ax.tick_params(direction="out", length=4, width=1.0)
ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.5, zorder=0)
ax.set_axisbelow(True)

fig.tight_layout(pad=0.7)

out_png = OUT / "S7_soc_by_latitude.png"
out_pdf = OUT / "S7_soc_by_latitude.pdf"
fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
fig.savefig(out_pdf, bbox_inches="tight", facecolor="white", edgecolor="none")
plt.close(fig)

print(f"Saved: {out_png}")
print(f"Saved: {out_pdf}")
print("Latitude-band summary:")
print(f"  Highest mean SOC: {stats_df.loc[stats_df['mean'].idxmax(), 'label'].strip()} ({stats_df['mean'].max():.1f})")
print(f"  Lowest mean SOC: {stats_df.loc[stats_df['mean'].idxmin(), 'label'].strip()} ({stats_df['mean'].min():.1f})")
print(f"  Largest n: {stats_df.loc[stats_df['n'].idxmax(), 'label'].strip()} (n={stats_df['n'].max()})")
