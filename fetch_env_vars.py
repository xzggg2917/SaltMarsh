from __future__ import annotations

"""Fetch environmental covariates for CCN cores.

This script reconstructs the baseline covariates used in the paper:
- MAT and MAP from WorldClim v2.1
- pH and clay from SoilGrids v2.0
- salinity from CMEMS (placeholder: exact product access may vary)

It is designed for batch execution with resume support.
Outputs are written to ./env_outputs/
"""

from pathlib import Path
import time
import zipfile

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = Path(__file__).resolve().parent
TABLES = BASE / "tables"
OUT = BASE / "env_outputs"
OUT.mkdir(exist_ok=True)

CORES_PATH = TABLES / "CCN_cores.csv"
WORLDCLIM_ZIP = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_30s_bio.zip"
SOILGRIDS_API = "https://rest.isric.org/soilgrids/v2.0/properties/query"
CMEMS_NOTE = "CMEMS extraction requires product-specific dataset selection; see placeholder function."

BATCH_SIZE = 10
SLEEP_BETWEEN_POINTS = 0.8
MAX_RETRIES = 5


def make_session():
    s = requests.Session()
    s.trust_env = False
    retries = Retry(
        total=5,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    s.mount("https://", HTTPAdapter(max_retries=retries))
    s.mount("http://", HTTPAdapter(max_retries=retries))
    return s


def load_cores() -> pd.DataFrame:
    df = pd.read_csv(CORES_PATH, low_memory=False)
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    return df.dropna(subset=["latitude", "longitude"]).copy()


def download_worldclim_zip() -> Path:
    zip_path = OUT / "wc2.1_30s_bio.zip"
    if zip_path.exists() and zip_path.stat().st_size > 0:
        return zip_path
    session = make_session()
    with session.get(WORLDCLIM_ZIP, timeout=120, stream=True) as resp:
        resp.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return zip_path


def extract_worldclim_layers(zip_path: Path) -> dict[str, Path]:
    layers = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in ["wc2.1_30s_bio_1.tif", "wc2.1_30s_bio_12.tif"]:
            target = OUT / member
            if target.exists() and target.stat().st_size > 0:
                layers[member] = target
                continue
            with zf.open(member) as src, open(target, "wb") as dst:
                dst.write(src.read())
            layers[member] = target
    return layers


def sample_worldclim_from_files(cores: pd.DataFrame, tif1: Path, tif12: Path) -> pd.DataFrame:
    import rasterio

    out = cores[["study_id", "site_id", "core_id", "latitude", "longitude"]].copy()
    with rasterio.open(tif1) as src1, rasterio.open(tif12) as src12:
        pts = [(x, y) for x, y in zip(cores["longitude"].tolist(), cores["latitude"].tolist())]
        bio1 = np.array([v[0] if v else np.nan for v in src1.sample(pts)], dtype="float64")
        bio12 = np.array([v[0] if v else np.nan for v in src12.sample(pts)], dtype="float64")
        out["MAT"] = bio1 / 10.0
        out["MAP"] = bio12.astype(float)
    return out


def soilgrids_query(lat: float, lon: float, property_name: str, depth: str = "0-5cm", session=None) -> float:
    params = {
        "lat": lat,
        "lon": lon,
        "property": property_name,
        "depth": depth,
    }
    session = session or make_session()
    r = session.get(SOILGRIDS_API, params=params, timeout=120)
    r.raise_for_status()
    js = r.json()
    try:
        layers = js["properties"]["layers"]
        if not layers:
            return np.nan
        layer = layers[0]
        d_factor = layer.get("unit_measure", {}).get("d_factor", 1)
        depths = layer.get("depths", [])
        if not depths:
            return np.nan
        vals = depths[0].get("values", {})
        # Use the mean estimate and convert from SoilGrids' scaled integer representation.
        raw = vals.get("mean")
        if raw is None:
            raw = vals.get("Q0.5")
        if raw is None:
            return np.nan
        return float(raw) / float(d_factor)
    except Exception:
        return np.nan


def fetch_soilgrids_batch(cores: pd.DataFrame) -> pd.DataFrame:
    session = make_session()
    out_path = OUT / "soilgrids_partial.csv"
    rows = []
    if out_path.exists():
        try:
            existing = pd.read_csv(out_path)
            done_keys = set(zip(existing["study_id"], existing["site_id"], existing["core_id"]))
            rows = existing.to_dict(orient="records")
        except Exception:
            done_keys = set()
    else:
        done_keys = set()

    core_rows = cores[["study_id", "site_id", "core_id", "latitude", "longitude"]].reset_index(drop=True)
    for start in range(0, len(core_rows), BATCH_SIZE):
        batch = core_rows.iloc[start:start + BATCH_SIZE]
        for idx, r in enumerate(batch.itertuples(index=False), start=start):
            key = (r.study_id, r.site_id, r.core_id)
            if key in done_keys:
                continue
            lat = float(r.latitude)
            lon = float(r.longitude)
            ph = np.nan
            clay = np.nan
            for attempt in range(MAX_RETRIES):
                try:
                    ph = soilgrids_query(lat, lon, "phh2o", "0-5cm", session=session)
                    time.sleep(SLEEP_BETWEEN_POINTS)
                    clay = soilgrids_query(lat, lon, "clay", "0-5cm", session=session)
                    time.sleep(SLEEP_BETWEEN_POINTS)
                    break
                except Exception:
                    if attempt == MAX_RETRIES - 1:
                        ph, clay = np.nan, np.nan
                    else:
                        time.sleep(2 ** attempt)
            rows.append({
                "study_id": r.study_id,
                "site_id": r.site_id,
                "core_id": r.core_id,
                "pH": ph,
                "Clay": clay,
            })
            pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"saved soilgrids partial: {out_path} rows={len(rows)}")
    return pd.DataFrame(rows)


def fetch_cmems_salinity_placeholder(cores: pd.DataFrame) -> pd.DataFrame:
    return cores[["study_id", "site_id", "core_id"]].assign(Salinity=np.nan)


def main():
    cores = load_cores()

    worldclim_zip = download_worldclim_zip()
    layers = extract_worldclim_layers(worldclim_zip)
    climate = sample_worldclim_from_files(cores, layers["wc2.1_30s_bio_1.tif"], layers["wc2.1_30s_bio_12.tif"])

    soil = fetch_soilgrids_batch(cores)
    sal = fetch_cmems_salinity_placeholder(cores)

    env = (
        cores[["study_id", "site_id", "core_id", "latitude", "longitude"]]
        .merge(climate[["study_id", "site_id", "core_id", "MAT", "MAP"]], on=["study_id", "site_id", "core_id"], how="left")
        .merge(soil, on=["study_id", "site_id", "core_id"], how="left")
        .merge(sal, on=["study_id", "site_id", "core_id"], how="left")
    )

    env.to_csv(OUT / "ccn_environmental_covariates_raw.csv", index=False)
    core_meta = pd.read_csv(CORES_PATH, low_memory=False)
    merged = core_meta.merge(env, on=["study_id", "site_id", "core_id"], how="left")
    merged.to_csv(OUT / "ccn_cores_with_env.csv", index=False)

    print("Saved:", OUT / "ccn_environmental_covariates_raw.csv")
    print("Saved:", OUT / "ccn_cores_with_env.csv")
    print("Note:", CMEMS_NOTE)


if __name__ == "__main__":
    main()
