"""
Figure S4: compact top map + four bottom zooms.
- Tight margins / less whitespace
- Same SOC color scale for main map and zooms
- Full region names to avoid confusing abbreviations
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import ConnectionPatch
import cartopy.crs as ccrs
import cartopy.feature as cfeature

plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
plt.rcParams["font.size"] = 10
plt.rcParams["figure.dpi"] = 300

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "figures_combined"
OUT.mkdir(exist_ok=True)

for candidate in [
    BASE / "final_global_soc_base.csv",
    BASE / "step3_FINAL_dataset_ready_for_ML.csv",
    BASE / "model_artifacts" / "final_modeling_data.csv",
]:
    if candidate.exists():
        data_path = candidate
        break
else:
    raise FileNotFoundError("No suitable modeling table found.")

df = pd.read_csv(data_path, low_memory=False)
if "longitude" not in df.columns and "Longitude" in df.columns:
    df = df.rename(columns={"Longitude": "longitude", "Latitude": "latitude"})

lat_col = "latitude"
lon_col = "longitude"
soc_col = "soc_0_30cm_mg_ha" if "soc_0_30cm_mg_ha" in df.columns else "SOC_0_30cm"
if soc_col not in df.columns:
    raise KeyError("SOC column not found in input table.")

df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")
df[soc_col] = pd.to_numeric(df[soc_col], errors="coerce")
df = df.dropna(subset=[lat_col, lon_col, soc_col]).copy()

vmin = max(10.0, float(df[soc_col].quantile(0.05)))
vmax = min(500.0, float(df[soc_col].quantile(0.95)))
if vmax <= vmin:
    vmin, vmax = 10.0, 500.0
norm = Normalize(vmin=vmin, vmax=vmax)
cmap = LinearSegmentedColormap.from_list(
    "soc_paper",
    ["#313695", "#4575b4", "#74add1", "#fee090", "#f46d43", "#a50026"],
    N=256,
)


def data_bounds(lon_lo, lon_hi, lat_lo, lat_hi, pad_frac=0.08, min_pad_deg=2.0):
    sub = df[
        (df[lon_col] >= lon_lo)
        & (df[lon_col] <= lon_hi)
        & (df[lat_col] >= lat_lo)
        & (df[lat_col] <= lat_hi)
    ]
    if len(sub) == 0:
        lon0, lon1, lat0, lat1 = lon_lo, lon_hi, lat_lo, lat_hi
    else:
        lon0 = float(sub[lon_col].min())
        lon1 = float(sub[lon_col].max())
        lat0 = float(sub[lat_col].min())
        lat1 = float(sub[lat_col].max())

    dlon = max(lon1 - lon0, 1e-6)
    dlat = max(lat1 - lat0, 1e-6)
    pad_lon = max(dlon * pad_frac, min_pad_deg)
    pad_lat = max(dlat * pad_frac, min_pad_deg)
    lon0 -= pad_lon
    lon1 += pad_lon
    lat0 -= pad_lat
    lat1 += pad_lat

    clon = 0.5 * (lon0 + lon1)
    clat = 0.5 * (lat0 + lat1)
    side = max(lon1 - lon0, lat1 - lat0)
    half = 0.5 * side
    return clon - half, clon + half, clat - half, clat + half


INSETS = [
    {"name": "North America", "search": (-170.0, -50.0, 10.0, 72.0), "color": "#1f77b4", "tag": "A"},
    {"name": "Europe", "search": (-25.0, 45.0, 30.0, 72.0), "color": "#2ca02c", "tag": "B"},
    {"name": "East Asia", "search": (95.0, 150.0, 10.0, 55.0), "color": "#d62728", "tag": "C"},
    {"name": "Australia", "search": (105.0, 165.0, -50.0, 0.0), "color": "#9467bd", "tag": "D"},
]

for item in INSETS:
    s0, s1, s2, s3 = item["search"]
    item["bounds"] = data_bounds(s0, s1, s2, s3, pad_frac=0.10, min_pad_deg=2.5)


def plot_points(ax, data, size):
    return ax.scatter(
        data[lon_col].to_numpy(),
        data[lat_col].to_numpy(),
        c=data[soc_col].to_numpy(),
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        norm=norm,
        s=size,
        alpha=0.95,
        linewidths=0.25,
        edgecolors="0.15",
        zorder=6,
    )


def lonlat_to_proj(ax, lon, lat):
    return ax.projection.transform_point(lon, lat, ccrs.PlateCarree())


fig = plt.figure(figsize=(13.2, 8.8))

ax = fig.add_axes([0.02, 0.34, 0.86, 0.60], projection=ccrs.Robinson())
ax.set_global()
ax.set_facecolor("#BFD9EC")
ax.stock_img()
ax.coastlines(resolution="110m", color="#4a4a4a", linewidth=0.35)
ax.gridlines(draw_labels=False, linewidth=0.25, color="gray", alpha=0.2, linestyle="--")

sc = plot_points(ax, df, size=18)

for item in INSETS:
    lon0, lon1, lat0, lat1 = item["bounds"]
    xs = [lon0, lon1, lon1, lon0, lon0]
    ys = [lat0, lat0, lat1, lat1, lat0]
    ax.plot(xs, ys, transform=ccrs.PlateCarree(), color=item["color"], linewidth=1.5, zorder=8)
    tx, ty = lonlat_to_proj(ax, 0.5 * (lon0 + lon1), lat1)
    ax.text(
        tx,
        ty,
        item["tag"],
        color=item["color"],
        fontsize=10,
        fontweight="bold",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=item["color"], alpha=0.92, linewidth=0.8),
        zorder=12,
    )

ax.set_title(
    "Global Salt Marsh Soil Organic Carbon Density\n"
    f"(n = {len(df):,} sites)",
    fontweight="bold",
    pad=6,
)
ax.text(
    0.01,
    0.98,
    f"n = {len(df):,}",
    transform=ax.transAxes,
    va="top",
    ha="left",
    fontsize=10,
    fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#333333", alpha=0.92),
    zorder=20,
)

cax = fig.add_axes([0.895, 0.36, 0.018, 0.54])
cbar = fig.colorbar(sc, cax=cax)
cbar.set_label("SOC Density (Mg C/ha)", fontweight="bold", fontsize=10)
cbar.outline.set_linewidth(0.8)

n_panels = 4
left = 0.02
right = 0.88
gap = 0.010
usable = right - left - (n_panels - 1) * gap
panel = usable / n_panels
panel_y = 0.105  # push bottom zooms further up toward the main map

inset_axes = []
for i, item in enumerate(INSETS):
    lon0, lon1, lat0, lat1 = item["bounds"]
    x0 = left + i * (panel + gap)

    ax_in = fig.add_axes([x0, panel_y, panel, panel], projection=ccrs.PlateCarree(), zorder=10)
    ax_in.set_extent([lon0, lon1, lat0, lat1], crs=ccrs.PlateCarree())
    ax_in.set_aspect("equal", adjustable="box")
    ax_in.set_facecolor("#cfe5f5")
    try:
        ax_in.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="#cfe5f5", edgecolor="none", zorder=0)
        ax_in.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#d8e8c8", edgecolor="none", zorder=0)
        ax_in.add_feature(cfeature.COASTLINE.with_scale("110m"), edgecolor="#7a8a70", linewidth=0.35, zorder=1)
    except Exception:
        ax_in.coastlines(resolution="110m", color="#7a7a7a", linewidth=0.4)

    sub = df[
        (df[lon_col] >= lon0)
        & (df[lon_col] <= lon1)
        & (df[lat_col] >= lat0)
        & (df[lat_col] <= lat1)
    ].copy()

    plot_points(ax_in, sub, size=36)

    ax_in.set_title(
        f"{item['name']}  (n={len(sub):,})",
        fontsize=9,
        fontweight="bold",
        color=item["color"],
        pad=2,
    )
    for spine in ax_in.spines.values():
        spine.set_edgecolor(item["color"])
        spine.set_linewidth(1.6)

    inset_axes.append((item, ax_in))

for item, ax_in in inset_axes:
    lon0, lon1, lat0, lat1 = item["bounds"]
    sx, sy = lonlat_to_proj(ax, 0.5 * (lon0 + lon1), lat0)
    con = ConnectionPatch(
        xyA=(sx, sy),
        coordsA=ax.transData,
        xyB=(0.5, 1.0),
        coordsB=ax_in.transAxes,
        axesA=ax,
        axesB=ax_in,
        color=item["color"],
        linewidth=0.9,
        linestyle=(0, (2, 2)),
        alpha=0.7,
        zorder=30,
    )
    fig.add_artist(con)

out_png = OUT / "S4_global_soc_map.png"
out_pdf = OUT / "S4_global_soc_map.pdf"
plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.06)
plt.savefig(out_pdf, bbox_inches="tight", facecolor="white", pad_inches=0.06)
plt.close(fig)

print(f"Saved: {out_png}")
print(f"Saved: {out_pdf}")
print(f"Rows: {len(df):,}")
