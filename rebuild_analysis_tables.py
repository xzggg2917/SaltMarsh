from __future__ import annotations

from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent / "tables"
OUT = Path(__file__).resolve().parent / "restored_tables"
OUT.mkdir(exist_ok=True)

sites = pd.read_csv(BASE / "CCN_sites.csv")
cores = pd.read_csv(BASE / "CCN_cores.csv")
methods = pd.read_csv(BASE / "CCN_methods.csv")
depth = pd.read_csv(BASE / "CCN_depthseries.csv", low_memory=False)
impacts = pd.read_csv(BASE / "CCN_impacts.csv")
species = pd.read_csv(BASE / "CCN_species.csv")

# Normalize key fields
for df in [sites, cores, methods, depth, impacts, species]:
    for col in [c for c in df.columns if c in ["latitude","longitude","elevation","max_depth","dry_bulk_density","fraction_carbon","fraction_organic_matter","depth_min","depth_max"]]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Core-level master table
core_master = cores.merge(
    sites,
    on=["study_id", "site_id"],
    how="left",
    suffixes=("_core", "_site"),
)
core_master = core_master.merge(
    impacts.drop_duplicates(["study_id", "site_id", "core_id"]),
    on=["study_id", "site_id", "core_id"],
    how="left",
)
core_master = core_master.merge(
    species.drop_duplicates(["study_id", "site_id", "core_id"]),
    on=["study_id", "site_id", "core_id"],
    how="left",
)

# Add dominant species and impact counts
species_summary = (
    species.groupby(["study_id", "site_id", "core_id"])['species_code']
    .agg(lambda s: s.dropna().iloc[0] if s.dropna().shape[0] else pd.NA)
    .reset_index(name="dominant_species")
)
impact_summary = (
    impacts.groupby(["study_id", "site_id", "core_id"])['impact_class']
    .agg(lambda s: s.dropna().iloc[0] if s.dropna().shape[0] else pd.NA)
    .reset_index(name="impact_class_first")
)
core_master = core_master.drop(columns=[c for c in ["species_code", "code_type", "habitat_y"] if c in core_master.columns], errors="ignore")
core_master = core_master.merge(species_summary, on=["study_id", "site_id", "core_id"], how="left")
core_master = core_master.merge(impact_summary, on=["study_id", "site_id", "core_id"], how="left")

# Depth-level master table
method_cols = [c for c in methods.columns if c != "study_id"]
depth_master = depth.merge(methods, on=["study_id", "method_id"], how="left", suffixes=("", "_method"))
depth_master = depth_master.merge(
    cores[["study_id", "site_id", "core_id", "latitude", "longitude", "country", "admin_division", "habitat", "vegetation_class", "salinity_class", "inundation_class", "max_depth"]],
    on=["study_id", "site_id", "core_id"],
    how="left",
)

# Standardized analysis table from core/depth aggregates
# One row per core, with summary statistics from depthseries
agg = depth.groupby(["study_id", "site_id", "core_id"], dropna=False).agg(
    depth_top=("depth_min", "min"),
    depth_bottom=("depth_max", "max"),
    mean_bulk_density=("dry_bulk_density", "mean"),
    mean_fraction_carbon=("fraction_carbon", "mean"),
    mean_fraction_organic_matter=("fraction_organic_matter", "mean"),
    n_layers=("sample_id", "count"),
).reset_index()
analysis = core_master.merge(agg, on=["study_id", "site_id", "core_id"], how="left")

# Compute a crude SOC density proxy where possible
# Not a replacement for publication-grade calculation; intended as reconstructed analytical table.
analysis["soc_density_proxy"] = analysis["mean_fraction_carbon"] * analysis["mean_bulk_density"] * (analysis["depth_bottom"] - analysis["depth_top"]) * 100.0
analysis["soc_density_proxy"] = pd.to_numeric(analysis["soc_density_proxy"], errors="coerce")

# Select columns for software/paper use
analysis_cols = [
    "study_id","site_id","core_id","country","admin_division","habitat","vegetation_class","salinity_class","inundation_class",
    "latitude","longitude","elevation","max_depth","year","month","day","n_layers","depth_top","depth_bottom",
    "mean_bulk_density","mean_fraction_carbon","mean_fraction_organic_matter","soc_density_proxy","impact_class_first","dominant_species",
]
analysis_out = analysis[[c for c in analysis_cols if c in analysis.columns]].copy()

# Save outputs
core_master.to_csv(OUT / "ccn_core_master_restored.csv", index=False)
depth_master.to_csv(OUT / "ccn_depth_master_restored.csv", index=False)
analysis_out.to_csv(OUT / "ccn_analysis_restored.csv", index=False)

# Recreate a software-friendly compact table
compact = analysis_out.rename(columns={
    "latitude": "Latitude",
    "longitude": "Longitude",
    "mean_bulk_density": "BulkDensity",
    "mean_fraction_carbon": "FractionCarbon",
    "soc_density_proxy": "SOC_proxy",
})
compact.to_csv(OUT / "software_display_table.csv", index=False)

print("restored outputs written to", OUT)
print("core_master", core_master.shape)
print("depth_master", depth_master.shape)
print("analysis", analysis_out.shape)
