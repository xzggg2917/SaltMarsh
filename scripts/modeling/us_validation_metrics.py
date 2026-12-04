"""Summarize US-only prediction error and ranking performance.

The script evaluates four validation schemes and a learning curve on the
fixed site-independent test set. Metrics include R², Spearman correlation,
and MAE scaled by the US SOC standard deviation and interquartile range.
Outputs are written under ``model_artifacts/model_validation/us_validation``.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent

spec = importlib.util.spec_from_file_location(
    "global_spatial_validation", ROOT / "global_spatial_validation.py"
)
spcv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spcv)

make_model = spcv.make_model
evaluate = spcv.evaluate
FEATURES_ALL = spcv.FEATURES_ALL
FEATURES_NOGEO = spcv.FEATURES_NOGEO
TARGET = spcv.TARGET
SEED = spcv.SEED

OUT = spcv.OUT / "us_validation"
FIG = OUT / "plots"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

N_REP = 15
TRAIN_SIZES = [25, 50, 100, 200, 400, 800, 1200, 1600]
US_SD = None   # filled in main
US_IQR = None  # filled in main


def _spearman(a, b) -> float:
    """scipy>=1.9 uses .statistic, older uses .correlation."""
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    r = spearmanr(a, b)
    return float(getattr(r, "statistic", getattr(r, "correlation", float("nan"))))


def evaluate_extra(df, folds, features, label):
    """Like 04.evaluate but also returns Spearman, MAE/SD, region-centred R²."""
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
        y_te = y[te]
        # region-centred: remove training-set mean from test predictions
        tr_mean = y[tr].mean()
        rc_pred = pred - tr_mean
        rc_y = y_te - tr_mean
        denom = float(np.sum((rc_y - rc_y.mean()) ** 2))
        rc_r2 = 1.0 - float(np.sum((rc_y - rc_pred) ** 2)) / denom if denom > 1e-9 else np.nan
        sp = _spearman(y_te, pred)
        per_fold.append({
            "fold": i, "n_train": len(tr), "n_test": len(te),
            "r2": r2_score(y_te, pred),
            "rmse": float(np.sqrt(mean_squared_error(y_te, pred))),
            "mae": float(mean_absolute_error(y_te, pred)),
            "spearman": float(sp),
            "region_centred_r2": float(rc_r2),
        })
    mask = np.isfinite(oof)
    y_ev = y[mask]; p_ev = oof[mask]
    summary = {
        "scheme": label,
        "n_folds": len(per_fold),
        "n_evaluated": int(mask.sum()),
        "r2_pooled": float(r2_score(y_ev, p_ev)),
        "rmse_pooled": float(np.sqrt(mean_squared_error(y_ev, p_ev))),
        "mae_pooled": float(mean_absolute_error(y_ev, p_ev)),
        "spearman_pooled": float(_spearman(y_ev, p_ev)) if len(y_ev) > 2 else np.nan,
        "mae_over_sd": float(np.mean([f["mae"] for f in per_fold]) / US_SD),
        "mae_over_iqr": float(np.mean([f["mae"] for f in per_fold]) / US_IQR),
        "region_centred_r2_mean": float(np.nanmean([f["region_centred_r2"] for f in per_fold])),
        "r2_mean": float(np.mean([f["r2"] for f in per_fold])),
        "r2_median": float(np.median([f["r2"] for f in per_fold])),
    }
    return {"summary": summary, "folds": per_fold, "oof": oof}


def main() -> None:
    global US_SD, US_IQR
    df = spcv.load_modeling_dataset()
    us = df[df["country"] == "United States"].copy().reset_index(drop=True)
    y_us = us[TARGET]
    US_SD = float(y_us.std(ddof=1))
    US_IQR = float(y_us.quantile(0.75) - y_us.quantile(0.25))
    print(f"US n={len(us)}, sites={us['site_id'].nunique()}, studies={us['study_id'].nunique()}")
    print(f"US SD={US_SD:.1f}, IQR={US_IQR:.1f}, mean={y_us.mean():.1f}")

    rows = []
    idx = np.arange(len(us))

    # U1 random 80/20
    lat_bin = pd.cut(us["latitude"], bins=[0, 30, 40, 50, 60, 90], labels=False)
    tr, te = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=lat_bin)
    for features, tag in [(FEATURES_ALL, "with_geo"), (FEATURES_NOGEO, "no_geo")]:
        r = evaluate_extra(us, [(tr, te)], features, "U1_US_random_8020")
        rows.append({**r["summary"], "analysis": "U1_random", "feature_set": tag})
        print(f"  U1 {tag:9s} R²={r['summary']['r2_pooled']:+.3f} "
              f"rho={r['summary']['spearman_pooled']:+.3f} "
              f"MAE/SD={r['summary']['mae_over_sd']:.2f} "
              f"RC-R²={r['summary']['region_centred_r2_mean']:+.3f}")

    # U2 site-grouped 5-fold
    gkf = GroupKFold(n_splits=5)
    for features, tag in [(FEATURES_ALL, "with_geo"), (FEATURES_NOGEO, "no_geo")]:
        folds = list(gkf.split(np.arange(len(us)).reshape(-1, 1), groups=us["site_id"].values))
        r = evaluate_extra(us, folds, features, "U2_US_site_grouped_5fold")
        rows.append({**r["summary"], "analysis": "U2_site_grouped", "feature_set": tag})
        print(f"  U2 {tag:9s} R²={r['summary']['r2_pooled']:+.3f} "
              f"rho={r['summary']['spearman_pooled']:+.3f} "
              f"MAE/SD={r['summary']['mae_over_sd']:.2f} "
              f"RC-R²={r['summary']['region_centred_r2_mean']:+.3f}")

    # U3 leave-one-study-out
    studies = us["study_id"].unique()
    v3 = []
    for s in studies:
        te = np.where(us["study_id"].values == s)[0]
        tr = np.where(us["study_id"].values != s)[0]
        if len(te) >= 5 and len(tr) >= 30:
            v3.append((tr, te))
    for features, tag in [(FEATURES_ALL, "with_geo"), (FEATURES_NOGEO, "no_geo")]:
        r = evaluate_extra(us, v3, features, "U3_US_leave_one_study_out")
        rows.append({**r["summary"], "analysis": "U3_leave_one_study", "feature_set": tag})
        print(f"  U3 {tag:9s} R²={r['summary']['r2_pooled']:+.3f} "
              f"rho={r['summary']['spearman_pooled']:+.3f} "
              f"MAE/SD={r['summary']['mae_over_sd']:.2f} "
              f"RC-R²={r['summary']['region_centred_r2_mean']:+.3f}")

    # U4 leave-one-spatial-block-out (10x10 deg)
    block = ((us["latitude"] // 10 * 10).astype(int).astype(str) + "_" +
             (us["longitude"] // 10 * 10).astype(int).astype(str))
    v4 = []
    for b in pd.unique(block):
        te = np.where(block.values == b)[0]
        tr = np.where(block.values != b)[0]
        if len(te) >= 30:
            v4.append((tr, te))
    for features, tag in [(FEATURES_ALL, "with_geo"), (FEATURES_NOGEO, "no_geo")]:
        r = evaluate_extra(us, v4, features, "U4_US_spatial_block_LOO")
        rows.append({**r["summary"], "analysis": "U4_spatial_block", "feature_set": tag})
        print(f"  U4 {tag:9s} R²={r['summary']['r2_pooled']:+.3f} "
              f"rho={r['summary']['spearman_pooled']:+.3f} "
              f"MAE/SD={r['summary']['mae_over_sd']:.2f} "
              f"RC-R²={r['summary']['region_centred_r2_mean']:+.3f}")

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "us_validation_summary.csv", index=False)

    # learning curve
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, te_idx = next(gss.split(np.arange(len(us)).reshape(-1, 1), groups=us["site_id"].values))
    train_pool = us.iloc[tr_idx].reset_index(drop=True)
    test_fixed = us.iloc[te_idx].reset_index(drop=True)
    print(f"\nLC: train pool n={len(train_pool)} ({len(train_pool['site_id'].unique())} sites), "
          f"fixed test n={len(test_fixed)} ({len(test_fixed['site_id'].unique())} sites)")

    lc_rows = []
    rng = np.random.default_rng(SEED)
    for features, tag in [(FEATURES_ALL, "with_geo"), (FEATURES_NOGEO, "no_geo")]:
        m = make_model()
        m.fit(train_pool[features].values, train_pool[TARGET].values)
        pred = m.predict(test_fixed[features].values)
        y_t = test_fixed[TARGET].values
        lc_rows.append({"n_train": len(train_pool), "feature_set": tag, "replicate": "full",
                        "r2": r2_score(y_t, pred),
                        "spearman": float(spearmanr(y_t, pred).statistic),
                        "mae": float(mean_absolute_error(y_t, pred)),
                        "mae_over_sd": float(mean_absolute_error(y_t, pred) / US_SD),
                        "rmse": float(np.sqrt(mean_squared_error(y_t, pred)))})

    for n in TRAIN_SIZES:
        if n > len(train_pool):
            continue
        for features, tag in [(FEATURES_ALL, "with_geo"), (FEATURES_NOGEO, "no_geo")]:
            rs, ss, ms = [], [], []
            for rep in range(N_REP):
                sub = train_pool.sample(n=n, random_state=int(rng.integers(0, 1 << 31)))
                m = make_model()
                m.fit(sub[features].values, sub[TARGET].values)
                pred = m.predict(test_fixed[features].values)
                y_t = test_fixed[TARGET].values
                rs.append(r2_score(y_t, pred))
                ss.append(float(_spearman(y_t, pred)))
                ms.append(float(mean_absolute_error(y_t, pred)))
            lc_rows.append({
                "n_train": n, "feature_set": tag, "replicate": "mean",
                "r2": float(np.mean(rs)), "r2_sd": float(np.std(rs)),
                "spearman": float(np.mean(ss)), "spearman_sd": float(np.std(ss)),
                "mae": float(np.mean(ms)),
                "mae_over_sd": float(np.mean(ms) / US_SD),
            })
    lc = pd.DataFrame(lc_rows)
    lc.to_csv(OUT / "us_spearman_learning_curve.csv", index=False)

    _plot(us, summary, lc)
    print(f"\nWrote {FIG / 'us_validation_metrics.png'}")


def _plot(us, summary, lc):
    C_BLUE = "#3B6EA5"
    C_GREEN = "#1B7F79"
    C_RED = "#C0392B"
    C_DARK = "#8B0000"

    fig, axes = plt.subplots(
        1, 2, figsize=(9.4, 3.7), dpi=300,
        gridspec_kw={"width_ratios": [1.00, 1.05]},
        constrained_layout=True,
    )

    # ---------------- panel (a): error relative to natural variation ----------------
    ax = axes[0]
    order = ["U1_random", "U2_site_grouped", "U3_leave_one_study", "U4_spatial_block"]
    labels = [
        "U1 random\n80/20",
        "U2 site-grouped\n5-fold",
        "U3 leave-one-\nstudy-out",
        "U4 spatial\nblock LOO",
    ]
    w = (summary[summary["feature_set"] == "with_geo"]
         .set_index("analysis").loc[order].reset_index())

    ypos = np.arange(len(order))[::-1]
    mae_sd = w["mae_over_sd"].values
    rho = w["spearman_pooled"].values

    ax.barh(ypos, mae_sd, height=0.56,
            color=[C_BLUE, C_GREEN, C_RED, C_DARK], alpha=0.92,
            edgecolor="white", linewidth=0.8)
    for yi, v, r in zip(ypos, mae_sd, rho):
        ax.text(v + 0.035, yi, f"{v:.2f}×SD   ρ={r:+.2f}",
                va="center", ha="left", fontsize=8.0)

    ax.axvline(1.0, color="#555555", ls=":", lw=1.1)
    ax.annotate("error = 1 SD", xy=(1.0, -0.62), fontsize=7.2,
                ha="center", va="bottom", color="#555555")

    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=8.2)
    ax.set_ylim(-0.75, len(order) - 0.35)
    ax.set_xlim(0, max(mae_sd) * 1.62)
    ax.set_xlabel("Test MAE / US SD   (lower = better)", fontsize=9.0)
    ax.set_title("(a) US-only CV: error relative to\nnatural SOC variation",
                 fontsize=9.0, fontweight="bold", pad=7)
    ax.tick_params(axis="x", labelsize=8.0)
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # ---------------- panel (b): learning curve ----------------
    ax2 = axes[1]
    lg = lc[lc["replicate"] == "mean"]
    for tag, col, lab in [("with_geo", C_BLUE, "with coordinates"),
                          ("no_geo", C_GREEN, "without coordinates")]:
        sub = lg[lg["feature_set"] == tag].sort_values("n_train")
        ax2.errorbar(sub["n_train"], sub["spearman"], yerr=sub["spearman_sd"],
                     fmt="o-", color=col, lw=1.7, ms=5.0, capsize=2.6,
                     label=lab, zorder=3)

    full = lc[lc["replicate"] == "full"]
    for tag, col in [("with_geo", C_BLUE), ("no_geo", C_GREEN)]:
        f = full[full["feature_set"] == tag]
        if len(f):
            ax2.plot([f["n_train"].iloc[0]], [f["spearman"].iloc[0]], "s",
                     color=col, ms=7, mec="white", mew=1.0, zorder=4)

    ax2.set_xscale("log")
    ax2.set_xticks([25, 100, 400, 1600, 2162])
    ax2.set_xticklabels(["25", "100", "400", "1600", "full"], fontsize=8.0)
    ax2.minorticks_off()
    ax2.set_xlim(20, 2900)
    ax2.set_ylim(-0.08, 0.82)
    ax2.set_xlabel("Number of US training cores", fontsize=9.0)
    ax2.set_ylabel("Spearman ρ  (fixed US test set)", fontsize=9.0)
    ax2.set_title("(b) Ranking ability vs.\ntraining density",
                 fontsize=9.0, fontweight="bold", pad=7)
    ax2.legend(fontsize=7.8, loc="lower right", frameon=False)
    ax2.tick_params(labelsize=8.0)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    fig.savefig(FIG / "us_validation_metrics.png", bbox_inches="tight")
    fig.savefig(FIG / "us_validation_metrics.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    if "--replot" in sys.argv:
        _plot(None,
              pd.read_csv(OUT / "us_validation_summary.csv"),
              pd.read_csv(OUT / "us_spearman_learning_curve.csv"))
        print(f"Redrew {FIG / 'us_validation_metrics.png'}")
    else:
        main()
