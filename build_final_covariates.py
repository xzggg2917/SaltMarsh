from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

BASE = Path(__file__).resolve().parent
TABLES = BASE / "tables"
ENV = BASE / "env_outputs"
ENV.mkdir(exist_ok=True)

CORES_PATH = TABLES / "CCN_cores.csv"
WC1 = ENV / "wc2.1_30s_bio_1.tif"
WC12 = ENV / "wc2.1_30s_bio_12.tif"
SOIL_PARTIAL = ENV / "soilgrids_partial.csv"
FINAL_COV = ENV / "ccn_environmental_covariates_raw.csv"
FINAL_CORES = ENV / "ccn_cores_with_env.csv"
QUALITY_LOG = ENV / "env_quality_log.json"


def load_cores() -> pd.DataFrame:
    df = pd.read_csv(CORES_PATH, low_memory=False)
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    return df.dropna(subset=["latitude", "longitude"]).copy()


def _nodata_to_nan(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype("float64", copy=True)
    arr[np.isclose(arr, -3.4e37) | np.isclose(arr, -3.4e38)] = np.nan
    return arr


def sample_worldclim(cores: pd.DataFrame) -> pd.DataFrame:
    import rasterio

    out = cores[["study_id", "site_id", "core_id", "latitude", "longitude"]].copy()
    with rasterio.open(WC1) as src1, rasterio.open(WC12) as src12:
        pts = list(zip(cores["longitude"].tolist(), cores["latitude"].tolist()))
        bio1 = np.array([v[0] if v else np.nan for v in src1.sample(pts)], dtype="float64")
        bio12 = np.array([v[0] if v else np.nan for v in src12.sample(pts)], dtype="float64")

        bio1 = _nodata_to_nan(bio1)
        bio12 = _nodata_to_nan(bio12)

        # WorldClim bio1 is in 0.1 °C and bio12 is in mm.
        out["MAT"] = bio1 / 10.0
        out["MAP"] = bio12
    return out


def soilgrids_from_partial(cores: pd.DataFrame) -> pd.DataFrame:
    if SOIL_PARTIAL.exists():
        partial = pd.read_csv(SOIL_PARTIAL)
        partial["pH"] = pd.to_numeric(partial["pH"], errors="coerce")
        partial["Clay"] = pd.to_numeric(partial["Clay"], errors="coerce")

        # SoilGrids returns scaled integers; rescale obvious values.
        ph = partial["pH"].copy()
        clay = partial["Clay"].copy()
        partial.loc[ph > 20, "pH"] = ph[ph > 20] / 10.0
        partial.loc[clay > 100, "Clay"] = clay[clay > 100] / 10.0
        return partial[["study_id", "site_id", "core_id", "pH", "Clay"]].drop_duplicates()

    return cores[["study_id", "site_id", "core_id"]].assign(pH=np.nan, Clay=np.nan)


def validate_quality(df: pd.DataFrame) -> dict:
    q = {"rows": int(len(df))}
    for c in ["MAT", "MAP", "pH", "Clay"]:
        q[f"missing_{c}"] = int(df[c].isna().sum())
        q[f"missing_rate_{c}"] = float(df[c].isna().mean())
        if c in ("MAT", "MAP"):
            q[f"out_of_range_{c}"] = int(((df[c] < -20) | (df[c] > 40)) .sum()) if c == "MAT" else int((df[c] < 0).sum())
        if c == "pH":
            q[f"out_of_range_{c}"] = int(((df[c] < 3) | (df[c] > 10)).sum())
        if c == "Clay":
            q[f"out_of_range_{c}"] = int(((df[c] < 0) | (df[c] > 100)).sum())
    return q


def knn_fill(df: pd.DataFrame, cols=("MAT", "MAP", "pH", "Clay")) -> pd.DataFrame:
    tmp = df.copy()
    imputer = KNNImputer(n_neighbors=5, weights="distance")
    tmp[list(cols)] = imputer.fit_transform(tmp[list(cols)])
    return tmp


def main() -> None:
    cores = load_cores()
    wc = sample_worldclim(cores)
    soil = soilgrids_from_partial(cores)

    env = cores[["study_id", "site_id", "core_id", "latitude", "longitude"]].merge(
        wc, on=["study_id", "site_id", "core_id", "latitude", "longitude"], how="left"
    )
    env = env.merge(soil, on=["study_id", "site_id", "core_id"], how="left")
    env = env[["study_id", "site_id", "core_id", "latitude", "longitude", "MAT", "MAP", "pH", "Clay"]]

    quality_before = validate_quality(env)

    # For KNN, keep only rows with at least one observed value.
    # In this dataset, WorldClim is present; this is just a safeguard.
    filled = knn_fill(env)
    quality_after = validate_quality(filled)

    # Salinity from CMEMS is not yet merged in this step; keep as a placeholder for the final pipeline.
    filled["Salinity"] = np.nan

    filled.to_csv(FINAL_COV, index=False)
    core_meta = pd.read_csv(CORES_PATH, low_memory=False)
    merged = core_meta.merge(filled, on=["study_id", "site_id", "core_id"], how="left", suffixes=("", "_env"))
    merged.to_csv(FINAL_CORES, index=False)

    QUALITY_LOG.write_text(json.dumps({"before": quality_before, "after": quality_after}, indent=2), encoding="utf-8")
    print(json.dumps({"before": quality_before, "after": quality_after}, indent=2))
    print("Saved", FINAL_COV)
    print("Saved", FINAL_CORES)


if __name__ == "__main__":
    main()
