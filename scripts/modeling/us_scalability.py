"""Evaluate US-only model validation schemes and the R² learning curve.

The regional subset is ``country == "United States"``. Validation includes a
stratified random split, site-grouped folds, leave-one-study-out, and spatial
block holdout. The learning curve uses one fixed site-independent test set.
Outputs are written under ``model_artifacts/model_validation/us_scalability``.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent

# Reuse the global model configuration and validation helpers.
spec = importlib.util.spec_from_file_location(
    "global_spatial_validation", ROOT / "global_spatial_validation.py"
)
spcv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spcv)

make_model = spcv.make_model
evaluate = spcv.evaluate
FEATURES_ALL = spcv.FEATURES_ALL   # ["latitude", "longitude", "MAT", "MAP", "pH", "Clay"]
FEATURES_NOGEO = spcv.FEATURES_NOGEO  # ["MAT", "MAP", "pH", "Clay"]
TARGET = spcv.TARGET                # "soc_0_30cm_mg_ha"
SEED = spcv.SEED                    # 25

OUT = spcv.OUT / "us_scalability"
FIG = OUT / "plots"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

N_REP_LEARNING = 15          # learning-curve repeats per training size
TRAIN_SIZES = [25, 50, 100, 200, 400, 800, 1200, 1600]


def main() -> None:
    df = spcv.load_modeling_dataset()
    print(f"全球建模样本 n={len(df)}, 国家数={df['country'].nunique()}")
    us = df[df["country"] == "United States"].copy().reset_index(drop=True)
    print(f"美国样本 n={len(us)}, 站点={us['site_id'].nunique()}, 研究={us['study_id'].nunique()}")

    rows = []

    # ---------------- U1 random 80/20 ----------------
    lat_bin = pd.cut(us["latitude"], bins=[0, 30, 40, 50, 60, 90], labels=False)
    idx = np.arange(len(us))
    tr, te = train_test_split(
        idx, test_size=0.2, random_state=SEED, stratify=lat_bin)
    for features, tag in [(FEATURES_ALL, "with_geo"), (FEATURES_NOGEO, "no_geo")]:
        r = evaluate(us, [(tr, te)], features, "U1_US_random_8020")
        rows.append({**r["summary"], "analysis": "U1_random", "feature_set": tag})
        print(f"  U1 random {tag:9s} R²={r['summary']['r2_pooled']:+.4f} "
              f"RMSE={r['summary']['rmse_pooled']:7.2f} MAE={r['summary']['mae_pooled']:7.2f}")

    # ---------------- U2 site-grouped 5-fold ----------------
    gkf = GroupKFold(n_splits=5)
    for features, tag in [(FEATURES_ALL, "with_geo"), (FEATURES_NOGEO, "no_geo")]:
        folds = list(gkf.split(np.arange(len(us)).reshape(-1, 1), groups=us["site_id"].values))
        r = evaluate(us, folds, features, "U2_US_site_grouped_5fold")
        rows.append({**r["summary"], "analysis": "U2_site_grouped", "feature_set": tag})
        print(f"  U2 site-grouped {tag:9s} R²={r['summary']['r2_pooled']:+.4f} "
              f"RMSE={r['summary']['rmse_pooled']:7.2f}")

    # ---------------- U3 leave-one-study-out ----------------
    studies = us["study_id"].unique()
    v3 = []
    for s in studies:
        te = np.where(us["study_id"].values == s)[0]
        tr = np.where(us["study_id"].values != s)[0]
        if len(te) >= 5 and len(tr) >= 30:
            v3.append((tr, te))
    for features, tag in [(FEATURES_ALL, "with_geo"), (FEATURES_NOGEO, "no_geo")]:
        r = evaluate(us, v3, features, "U3_US_leave_one_study_out")
        rows.append({**r["summary"], "analysis": "U3_leave_one_study", "feature_set": tag})
        print(f"  U3 leave-one-study {tag:9s} R²={r['summary']['r2_pooled']:+.4f} "
              f"n_folds={r['summary']['n_folds']} median_dist={r['summary']['median_dist_km']:.1f} km")

    # ---------------- U4 leave-one-spatial-block-out (10x10 deg) ----------------
    block = ((us["latitude"] // 10 * 10).astype(int).astype(str) + "_" +
             (us["longitude"] // 10 * 10).astype(int).astype(str))
    v4 = []
    for b in pd.unique(block):
        te = np.where(block.values == b)[0]
        tr = np.where(block.values != b)[0]
        if len(te) >= 30:
            v4.append((tr, te))
    for features, tag in [(FEATURES_ALL, "with_geo"), (FEATURES_NOGEO, "no_geo")]:
        r = evaluate(us, v4, features, "U4_US_spatial_block_LOO")
        rows.append({**r["summary"], "analysis": "U4_spatial_block", "feature_set": tag})
        print(f"  U4 spatial-block {tag:9s} R²={r['summary']['r2_pooled']:+.4f} "
              f"n_folds={r['summary']['n_folds']} median_dist={r['summary']['median_dist_km']:.1f} km")

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "us_scalability_summary.csv", index=False)
    print(f"\nSaved {OUT / 'us_scalability_summary.csv'}")

    # ---------------- U5 learning curve ----------------
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_sites_idx, test_sites_idx = next(gss.split(
        np.arange(len(us)).reshape(-1, 1), groups=us["site_id"].values))
    train_pool = us.iloc[train_sites_idx].reset_index(drop=True)
    test_fixed = us.iloc[test_sites_idx].reset_index(drop=True)
    print(f"\n学习曲线：固定测试站点 n={len(test_fixed)}（{len(test_fixed['site_id'].unique())} 站点），"
          f"训练池 n={len(train_pool)}（{len(train_pool['site_id'].unique())} 站点）")

    lc_rows = []
    # reference: train on full pool, evaluate on fixed test
    for features, tag in [(FEATURES_ALL, "with_geo"), (FEATURES_NOGEO, "no_geo")]:
        m = make_model()
        m.fit(train_pool[features].values, train_pool[TARGET].values)
        pred = m.predict(test_fixed[features].values)
        lc_rows.append({"n_train": len(train_pool), "feature_set": tag, "replicate": "full",
                        "r2": r2_score(test_fixed[TARGET].values, pred),
                        "rmse": float(np.sqrt(mean_squared_error(test_fixed[TARGET].values, pred))),
                        "mae": float(mean_absolute_error(test_fixed[TARGET].values, pred))})

    rng = np.random.default_rng(SEED)
    for n in TRAIN_SIZES:
        if n > len(train_pool):
            continue
        for features, tag in [(FEATURES_ALL, "with_geo"), (FEATURES_NOGEO, "no_geo")]:
            scores_r2, scores_rmse, scores_mae = [], [], []
            for rep in range(N_REP_LEARNING):
                sub = train_pool.sample(n=n, random_state=int(rng.integers(0, 1 << 31)))
                m = make_model()
                m.fit(sub[features].values, sub[TARGET].values)
                pred = m.predict(test_fixed[features].values)
                y_t = test_fixed[TARGET].values
                scores_r2.append(r2_score(y_t, pred))
                scores_rmse.append(float(np.sqrt(mean_squared_error(y_t, pred))))
                scores_mae.append(float(mean_absolute_error(y_t, pred)))
            lc_rows.append({
                "n_train": n, "feature_set": tag, "replicate": "mean",
                "r2": float(np.mean(scores_r2)), "r2_sd": float(np.std(scores_r2)),
                "rmse": float(np.mean(scores_rmse)),
                "mae": float(np.mean(scores_mae)),
            })
    lc = pd.DataFrame(lc_rows)
    lc.to_csv(OUT / "us_r2_learning_curve.csv", index=False)
    print(f"Saved {OUT / 'us_r2_learning_curve.csv'}")

    # ---------------- figure ----------------
    _plot_figure(us, summary, lc)
    print(f"Saved {FIG / 'us_scalability.png'}")


def _plot_figure(us, summary, lc):
    C_A = "#1B7F79"; C_B = "#D98C2B"; C_C = "#9B3D5E"
    C_BLUE = "#3B6EA5"; C_RED = "#C0392B"

    fig = plt.figure(figsize=(8.2, 3.8), dpi=300)

    # ----- panel (a): scheme comparison -----
    ax = fig.add_axes([0.075, 0.21, 0.42, 0.70])
    w = summary[summary["feature_set"] == "with_geo"].copy()
    labels = {"U1_random": "U1 random 80/20", "U2_site_grouped": "U2 site-grouped",
              "U3_leave_one_study": "U3 leave-one-study", "U4_spatial_block": "U4 spatial block"}
    order = ["U1_random", "U2_site_grouped", "U3_leave_one_study", "U4_spatial_block"]
    w = w[w["analysis"].isin(order)]
    ypos = np.arange(len(order))[::-1]
    colors = {"U1_random": C_BLUE, "U2_site_grouped": C_C,
              "U3_leave_one_study": C_A, "U4_spatial_block": C_RED}
    for yi, an in zip(ypos, order):
        col = colors[an]
        row = w[w["analysis"] == an].iloc[0]
        ax.barh(yi, row["r2_pooled"], height=0.62, color=col, alpha=0.9, edgecolor="white")
        ax.text(row["r2_pooled"] + 0.015, yi, f"{row['r2_pooled']:+.3f}",
                va="center", fontsize=7.8)
    ax.set_yticks(ypos); ax.set_yticklabels([labels[a] for a in order], fontsize=8)
    ax.axvline(0, color="black", lw=0.9, ls="--")
    ax.set_xlim(-0.75, 0.85)
    ax.set_xlabel("Pooled R² (US cores only)", fontsize=8.6)
    ax.set_title("US-only CV schemes (with coordinates)", fontsize=9, fontweight="bold")
    ax.tick_params(labelsize=7.8)

    # ----- panel (b): learning curve -----
    ax2 = fig.add_axes([0.60, 0.22, 0.345, 0.70])
    lg = lc[lc["replicate"] == "mean"]
    for tag, col in [("with_geo", C_BLUE), ("no_geo", C_A)]:
        sub = lg[lg["feature_set"] == tag].sort_values("n_train")
        ax2.errorbar(sub["n_train"], sub["r2"], yerr=sub["r2_sd"], fmt="o-",
                     color=col, lw=1.6, ms=5, capsize=3, label="with coords" if tag == "with_geo" else "no coords")
    full = lc[lc["replicate"] == "full"]
    for tag, col in [("with_geo", C_BLUE), ("no_geo", C_A)]:
        f = full[full["feature_set"] == tag]
        if len(f):
            ax2.plot([f["n_train"].iloc[0]], [f["r2"].iloc[0]], "s", color=col, ms=6,
                     markeredgecolor="white", label=f"full train ({tag})" if tag == "with_geo" else "")
    ax2.set_xscale("log")
    ax2.set_xticks([25, 50, 100, 200, 400, 800, 1200, 1600, 2162])
    ax2.set_xticklabels(["25", "50", "100", "200", "400", "800", "1200", "1600", "full"],
                        fontsize=7.0, rotation=40, ha="right",
                        rotation_mode="anchor")
    ax2.set_xlabel("US training cores", fontsize=8.6)
    ax2.set_ylabel("R² on fixed US test set", fontsize=8.6)
    ax2.set_title("US learning curve (fixed test set)", fontsize=9, fontweight="bold")
    ax2.legend(fontsize=7.6, loc="lower right")
    ax2.tick_params(labelsize=7.8)
    ax2.set_ylim(-0.25, 1.0)

    fig.savefig(FIG / "us_scalability.png")
    fig.savefig(FIG / "us_scalability.pdf")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    if "--replot" in sys.argv:
        _plot_figure(None,
                     pd.read_csv(OUT / "us_scalability_summary.csv"),
                     pd.read_csv(OUT / "us_r2_learning_curve.csv"))
        print(f"Redrew {FIG / 'us_scalability.png'}")
    else:
        main()
