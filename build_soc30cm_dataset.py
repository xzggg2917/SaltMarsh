from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent / "tables"
OUT = Path(__file__).resolve().parent / "restored_tables"
OUT.mkdir(exist_ok=True)

DEPTH_LIMIT_CM = 30.0


def load_tables():
    cores = pd.read_csv(BASE / "CCN_cores.csv", low_memory=False)
    depth = pd.read_csv(BASE / "CCN_depthseries.csv", low_memory=False)
    sites = pd.read_csv(BASE / "CCN_sites.csv", low_memory=False)
    methods = pd.read_csv(BASE / "CCN_methods.csv", low_memory=False)
    impacts = pd.read_csv(BASE / "CCN_impacts.csv", low_memory=False)
    species = pd.read_csv(BASE / "CCN_species.csv", low_memory=False)
    return cores, depth, sites, methods, impacts, species


def to_numeric_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def interval_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    left = max(a0, b0)
    right = min(a1, b1)
    return max(0.0, right - left)


def compute_soc_interval(df: pd.DataFrame) -> pd.DataFrame:
    # Keep intervals with usable inputs
    df = df.copy()
    df = to_numeric_frame(df, ["depth_min", "depth_max", "dry_bulk_density", "fraction_carbon", "fraction_organic_matter"])
    df = df.dropna(subset=["depth_min", "depth_max"])
    df = df[df["depth_max"] > df["depth_min"]]
    df = df[df["depth_min"] < DEPTH_LIMIT_CM]

    # Standardize carbon concentration source
    # Prefer measured fraction_carbon, fallback to fraction_organic_matter converted via 0.58 if carbon is missing.
    df["carbon_pct"] = df["fraction_carbon"]
    fallback = df["carbon_pct"].isna() & df["fraction_organic_matter"].notna()
    df.loc[fallback, "carbon_pct"] = df.loc[fallback, "fraction_organic_matter"] * 0.58 * 100.0

    # Soil carbon density for the portion of each interval that falls in 0-30 cm
    df["overlap_cm"] = [interval_overlap(r.depth_min, r.depth_max, 0.0, DEPTH_LIMIT_CM) for r in df.itertuples(index=False)]
    df = df[df["overlap_cm"] > 0]
    # Mg C ha-1 for the overlapping thickness
    df["soc_mgha"] = (df["carbon_pct"] / 100.0) * df["dry_bulk_density"] * df["overlap_cm"] * 100.0
    df["bulk_density_mass_mgha"] = df["dry_bulk_density"] * df["overlap_cm"] * 100.0
    return df


def weighted_core_summary(intervals: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["study_id", "site_id", "core_id"]
    summaries = []
    for key, g in intervals.groupby(group_cols, dropna=False):
        g = g.sort_values(["depth_min", "depth_max"])
        total_overlap = g["overlap_cm"].sum()
        soc_total = g["soc_mgha"].sum()
        bd_mean = np.average(g["dry_bulk_density"].fillna(0), weights=g["overlap_cm"].clip(lower=0)) if total_overlap > 0 else np.nan
        c_mean = np.average(g["carbon_pct"].fillna(0), weights=g["overlap_cm"].clip(lower=0)) if total_overlap > 0 else np.nan
        fom_mean = np.average(g["fraction_organic_matter"].fillna(0), weights=g["overlap_cm"].clip(lower=0)) if total_overlap > 0 else np.nan
        min_depth = max(0.0, float(g["depth_min"].min()))
        max_depth = float(min(g["depth_max"].max(), DEPTH_LIMIT_CM))
        summaries.append({
            "study_id": key[0],
            "site_id": key[1],
            "core_id": key[2],
            "intervals_used": int(g.shape[0]),
            "covered_depth_cm": float(total_overlap),
            "depth_top_cm": min_depth,
            "depth_bottom_cm": max_depth,
            "bd_weighted_mean_g_cm3": float(bd_mean) if pd.notna(bd_mean) else np.nan,
            "carbon_pct_weighted_mean": float(c_mean) if pd.notna(c_mean) else np.nan,
            "fom_weighted_mean": float(fom_mean) if pd.notna(fom_mean) else np.nan,
            "soc_0_30cm_mg_ha": float(soc_total),
        })
    return pd.DataFrame(summaries)


def main():
    cores, depth, sites, methods, impacts, species = load_tables()
    intervals = compute_soc_interval(depth)
    summary = weighted_core_summary(intervals)

    # Rebuild a rich core table with site context and method/impact/species metadata
    core = cores.merge(sites, on=["study_id", "site_id"], how="left", suffixes=("", "_site"))
    core = core.merge(summary, on=["study_id", "site_id", "core_id"], how="left")
    core = core.merge(
        impacts.drop_duplicates(["study_id", "site_id", "core_id"]),
        on=["study_id", "site_id", "core_id"], how="left"
    )
    core = core.merge(
        species.groupby(["study_id", "site_id", "core_id"], dropna=False)["species_code"]
        .agg(lambda s: s.dropna().iloc[0] if s.dropna().shape[0] else pd.NA)
        .reset_index(name="dominant_species"),
        on=["study_id", "site_id", "core_id"], how="left"
    )

    # Add paper-style filter flags
    core["has_30cm_soc"] = core["soc_0_30cm_mg_ha"].notna()
    core["is_blue_carbon_habitat"] = core["habitat"].isin(["mangrove", "marsh"])
    core["keep_baseline"] = core["is_blue_carbon_habitat"] & core["has_30cm_soc"]

    # Save tables
    intervals.to_csv(OUT / "soc_30cm_intervals.csv", index=False)
    summary.to_csv(OUT / "soc_30cm_core_summary.csv", index=False)

    # Save a cleaned, analysis-friendly subset
    analysis_cols = [
        "study_id", "site_id", "core_id", "country", "admin_division", "habitat", "vegetation_class",
        "salinity_class", "inundation_class", "latitude", "longitude", "elevation", "max_depth",
        "year", "month", "day", "intervals_used", "covered_depth_cm", "depth_top_cm", "depth_bottom_cm",
        "bd_weighted_mean_g_cm3", "carbon_pct_weighted_mean", "fom_weighted_mean", "soc_0_30cm_mg_ha",
        "impact_class", "dominant_species", "has_30cm_soc", "is_blue_carbon_habitat", "keep_baseline"
    ]
    analysis = core[[c for c in analysis_cols if c in core.columns]].copy()
    analysis = analysis[analysis.get("keep_baseline", True)].copy()
    analysis.to_csv(OUT / "ccn_analysis_30cm_restored.csv", index=False)

    # Optional: a compact table for the desktop app
    compact = analysis.rename(columns={
        "latitude": "Latitude",
        "longitude": "Longitude",
        "soc_0_30cm_mg_ha": "SOC_0_30cm",
        "bd_weighted_mean_g_cm3": "BulkDensity",
        "carbon_pct_weighted_mean": "CarbonPct",
    })
    compact.to_csv(OUT / "software_display_30cm.csv", index=False)

    print("Wrote restored 30 cm SOC tables to", OUT)
    print("Intervals:", intervals.shape)
    print("Core summary:", summary.shape)
    print("Analysis:", analysis.shape)
    print("30cm coverage rate:", round(core['has_30cm_soc'].mean() * 100, 2), "%")


if __name__ == "__main__":
    main()
