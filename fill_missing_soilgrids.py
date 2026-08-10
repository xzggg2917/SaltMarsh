from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_env_vars import make_session, soilgrids_query

BASE = Path(__file__).resolve().parent
OUT = BASE / "env_outputs"
PARTIAL = OUT / "soilgrids_partial.csv"
CORES = BASE / "tables" / "CCN_cores.csv"

RETRIES = 8
SLEEP = 1.2


def main():
    if not PARTIAL.exists():
        raise FileNotFoundError(PARTIAL)

    df = pd.read_csv(PARTIAL)
    cores = pd.read_csv(CORES, low_memory=False)[["study_id", "site_id", "core_id", "latitude", "longitude"]]
    merged = cores.merge(df, on=["study_id", "site_id", "core_id"], how="left", suffixes=("", "_old"))

    # rows needing refill
    mask = merged["pH"].isna() | merged["Clay"].isna()
    todo = merged.loc[mask, ["study_id", "site_id", "core_id", "latitude", "longitude"]].copy()
    print("rows_to_refill", len(todo))

    session = make_session()
    updates = []
    for i, r in enumerate(todo.itertuples(index=False), start=1):
        ph = np.nan
        clay = np.nan
        for attempt in range(RETRIES):
            try:
                ph = soilgrids_query(float(r.latitude), float(r.longitude), "phh2o", "0-5cm", session=session)
                time.sleep(SLEEP)
                clay = soilgrids_query(float(r.latitude), float(r.longitude), "clay", "0-5cm", session=session)
                time.sleep(SLEEP)
                break
            except Exception:
                if attempt == RETRIES - 1:
                    ph, clay = np.nan, np.nan
                else:
                    time.sleep(2 ** attempt)
        updates.append({"study_id": r.study_id, "site_id": r.site_id, "core_id": r.core_id, "pH": ph, "Clay": clay})
        if i % 10 == 0:
            print("processed", i, "of", len(todo))

    upd = pd.DataFrame(updates)
    # overwrite values where available
    final = pd.concat([df.set_index(["study_id", "site_id", "core_id"]), upd.set_index(["study_id", "site_id", "core_id"])], axis=0)
    final = final[~final.index.duplicated(keep="last")].reset_index()
    final.to_csv(PARTIAL, index=False)
    print("saved", PARTIAL, "rows", len(final), "missing", int(final[["pH", "Clay"]].isna().any(axis=1).sum()))


if __name__ == "__main__":
    main()
