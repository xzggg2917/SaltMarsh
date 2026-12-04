"""Compare global Random Forest performance across validation schemes.

The script evaluates six global split strategies with and without geographic
coordinates and records the distance from each test core to its nearest
training core. Outputs are written under ``model_artifacts/model_validation``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modeling_common import OUT, load_modeling_dataset, save_json  # noqa: E402

FEATURES_ALL = ["latitude", "longitude", "MAT", "MAP", "pH", "Clay"]
FEATURES_NOGEO = ["MAT", "MAP", "pH", "Clay"]
TARGET = "soc_0_30cm_mg_ha"
SEED = 25


def make_model(seed: int = SEED) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=300, min_samples_leaf=5, max_features="sqrt",
        random_state=seed, n_jobs=-1,
    )


def evaluate(df: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]],
             features: list[str], label: str) -> dict:
    """在给定折定义下训练/评估，返回逐折与合并指标。"""
    X, y = df[features].values, df[TARGET].values
    oof = np.full(len(df), np.nan)
    per_fold = []
    for i, (tr, te) in enumerate(folds, 1):
        if len(tr) < 30 or len(te) < 5:
            continue
        model = make_model()
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        oof[te] = pred
        per_fold.append({
            "fold": i, "n_train": len(tr), "n_test": len(te),
            "r2": r2_score(y[te], pred),
            "rmse": float(np.sqrt(mean_squared_error(y[te], pred))),
            "mae": mean_absolute_error(y[te], pred),
            # 测试核到最近训练核的球面距离中位数（km）
            "median_dist_to_train_km": float(np.median(_nearest_km(
                df.iloc[te][["latitude", "longitude"]].values,
                df.iloc[tr][["latitude", "longitude"]].values))),
        })
    mask = np.isfinite(oof)
    r2s = [f["r2"] for f in per_fold]
    res = {
        "scheme": label, "features": "with_geo" if "latitude" in features else "no_geo",
        "n_folds": len(per_fold),
        "n_evaluated": int(mask.sum()),
        "r2_pooled": float(r2_score(y[mask], oof[mask])),
        "rmse_pooled": float(np.sqrt(mean_squared_error(y[mask], oof[mask]))),
        "mae_pooled": float(mean_absolute_error(y[mask], oof[mask])),
        "r2_mean": float(np.mean(r2s)),
        "r2_median": float(np.median(r2s)),
        "r2_min": float(np.min(r2s)),
        "r2_max": float(np.max(r2s)),
        "r2_first_fold": float(r2s[0]),
        "median_dist_km": float(np.median([f["median_dist_to_train_km"]
                                           for f in per_fold])),
    }
    return {"summary": res, "folds": per_fold, "oof": oof}


def _nearest_km(test_ll: np.ndarray, train_ll: np.ndarray) -> np.ndarray:
    """球面距离（haversine），返回每个测试点到最近训练点的距离。"""
    if len(train_ll) == 0:
        return np.full(len(test_ll), np.nan)
    lat1 = np.radians(test_ll[:, 0])[:, None]
    lon1 = np.radians(test_ll[:, 1])[:, None]
    lat2 = np.radians(train_ll[:, 0])[None, :]
    lon2 = np.radians(train_ll[:, 1])[None, :]
    dlat = lat1 - lat2
    dlon = lon1 - lon2
    h = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))).min(axis=1)


def main() -> None:
    df = load_modeling_dataset()
    print("=" * 78)
    print(f"样本: n={len(df)}, 站点={df['site_id'].nunique()}, "
          f"研究={df['study_id'].nunique()}")
    print("=" * 78)

    n = len(df)
    idx = np.arange(n)
    folds_all: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}

    # ---------------- V1 latitude-stratified random 80/20 ----------------
    tr, te = train_test_split(idx, test_size=0.2, random_state=SEED,
                              stratify=df["lat_bin"].values)
    folds_all["V1_random_80_20"] = [(tr, te)]

    # ---------------- V2 纬度带留一（10°） ----------------
    bands = df["lat_bin"].values
    v2 = []
    for b in np.unique(bands):
        te = idx[bands == b]
        tr = idx[bands != b]
        if len(te) >= 5:
            v2.append((tr, te))
    folds_all["V2_latband_LODO"] = v2

    # ---------------- V3 站点分组 5 折 ----------------
    gkf = GroupKFold(n_splits=5)
    folds_all["V3_site_grouped_5fold"] = list(
        gkf.split(idx.reshape(-1, 1), groups=df["site_id"].values))

    # ---------------- V4 空间分块留一（10°×20°） ----------------
    block = (
        (np.floor(df["latitude"].values / 10) * 10).astype(int).astype(str) + "_" +
        (np.floor(df["longitude"].values / 20) * 20).astype(int).astype(str)
    )
    df["spatial_block"] = block
    v4 = []
    for b in pd.unique(block):
        te = idx[block == b]
        if len(te) >= 20:
            v4.append((idx[block != b], te))
    folds_all["V4_spatial_block_LOO"] = v4

    # ---------------- V5 空间分块 5 折（按纬度归并） ----------------
    blk = (df.groupby("spatial_block")
             .agg(n=("core_id", "size"), lat=("latitude", "mean"))
             .sort_values("lat"))
    n_blocks = len(blk)
    assign = {b: i % 5 for i, b in enumerate(blk.index)}
    df["spatial_fold"] = df["spatial_block"].map(assign)
    v5 = []
    for f in range(5):
        te = idx[df["spatial_fold"].values == f]
        if len(te) >= 5:
            v5.append((idx[df["spatial_fold"].values != f], te))
    folds_all["V5_spatial_block_5fold"] = v5

    # ---------------- V6 five contiguous folds sorted by latitude ----------------
    order = np.argsort(df["latitude"].values)
    parts = np.array_split(order, 5)
    folds_all["V6_lat_sorted_5fold"] = [(np.setdiff1d(idx, p), p) for p in parts]

    print(f"折结构：V1=1 折, V2={len(v2)} 折(10°纬度带), V3=5 折(站点分组), "
          f"V4={len(v4)} 折({n_blocks} 个 10°×20° 网格块, 保留 n≥20), "
          f"V5=5 折, V6=5 折(按纬度排序的连续段)")

    # ---------------- 运行 ----------------
    rows, details = [], {}
    for scheme, folds in folds_all.items():
        for features, tag in [(FEATURES_ALL, "with_geo"), (FEATURES_NOGEO, "no_geo")]:
            r = evaluate(df, folds, features, scheme)
            rows.append(r["summary"])
            details[f"{scheme}|{tag}"] = r["folds"]
            print(f"  {scheme:26s} {tag:9s} 合并R²={r['summary']['r2_pooled']:+.4f} "
                  f"平均R²={r['summary']['r2_mean']:+.4f} "
                  f"RMSE={r['summary']['rmse_pooled']:6.2f} "
                  f"最近训练点中位距离={r['summary']['median_dist_km']:7.1f} km")

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "global_spatial_validation_summary.csv", index=False)

    # 逐折明细
    with pd.ExcelWriter(OUT / "global_spatial_validation_folds.xlsx") as w:
        for k, v in details.items():
            pd.DataFrame(v).to_excel(w, sheet_name=k[:31], index=False)

    # ---------------- 泄漏诊断 ----------------
    print("\n" + "=" * 78)
    print("训练/测试空间重叠诊断（测试核附近是否存在训练核）")
    print("=" * 78)
    leak_rows = []
    for scheme, folds in folds_all.items():
        per = []
        for tr, te in folds:
            if len(tr) < 30 or len(te) < 5:
                continue
            per.append(_nearest_km(df.iloc[te][["latitude", "longitude"]].values,
                                   df.iloc[tr][["latitude", "longitude"]].values))
        if not per:
            continue
        d = np.concatenate(per)
        row = {"scheme": scheme, "n_test": int(len(d)),
               "pct_within_1km": float((d <= 1).mean() * 100),
               "pct_within_10km": float((d <= 10).mean() * 100),
               "pct_within_50km": float((d <= 50).mean() * 100),
               "median_km": float(np.median(d))}
        leak_rows.append(row)
        print(f"{scheme:26s} n_test={row['n_test']:5d}  "
              f"≤1km {row['pct_within_1km']:5.1f}%  ≤10km {row['pct_within_10km']:5.1f}%  "
              f"≤50km {row['pct_within_50km']:5.1f}%  中位 {row['median_km']:7.1f} km")
    pd.DataFrame(leak_rows).to_csv(
        OUT / "global_spatial_overlap_diagnostic.csv", index=False
    )

    print("\n" + "=" * 78)
    print("关键对比")
    print("=" * 78)
    def get(s, f):
        return res[(res["scheme"] == s) & (res["features"] == f)].iloc[0]

    for s in folds_all:
        a, b = get(s, "with_geo"), get(s, "no_geo")
        print(f"{s:26s} 含经纬度 R²={a['r2_pooled']:+.3f} | "
              f"不含经纬度 R²={b['r2_pooled']:+.3f} | Δ={a['r2_pooled'] - b['r2_pooled']:+.3f}")

    summary = {
        "n_samples": int(n), "n_sites": int(df["site_id"].nunique()),
        "schemes": res.to_dict("records"),
        "random_split_with_geo_r2": float(get("V1_random_80_20", "with_geo")["r2_pooled"]),
        "spatial_block_loo_with_geo_r2": float(get("V4_spatial_block_LOO", "with_geo")["r2_pooled"]),
        "spatial_block_loo_no_geo_r2": float(get("V4_spatial_block_LOO", "no_geo")["r2_pooled"]),
        "site_grouped_with_geo_r2": float(get("V3_site_grouped_5fold", "with_geo")["r2_pooled"]),
        "site_grouped_no_geo_r2": float(get("V3_site_grouped_5fold", "no_geo")["r2_pooled"]),
        "lat_sorted_with_geo_r2_mean": float(get("V6_lat_sorted_5fold", "with_geo")["r2_mean"]),
        "lat_sorted_no_geo_r2_mean": float(get("V6_lat_sorted_5fold", "no_geo")["r2_mean"]),
    }
    save_json(summary, "global_spatial_validation.json")
    print("\nSaved global spatial-validation summaries and diagnostics.")


if __name__ == "__main__":
    main()
