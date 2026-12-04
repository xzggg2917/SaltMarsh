"""Calculate US model importance on the fixed site-independent test set."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from modeling_common import OUT
import importlib.util

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "global_spatial_validation", ROOT / "global_spatial_validation.py"
)
spcv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spcv)

FEATURES = spcv.FEATURES_ALL
TARGET = spcv.TARGET
SEED = spcv.SEED
RESULTS = OUT / "us_site_holdout_feature_importance"
RESULTS.mkdir(parents=True, exist_ok=True)


def main() -> None:
    import shap

    data = spcv.load_modeling_dataset()
    us = data[data["country"] == "United States"].copy().reset_index(drop=True)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(
        splitter.split(np.arange(len(us)).reshape(-1, 1), groups=us["site_id"])
    )
    train = us.iloc[train_idx]
    test = us.iloc[test_idx]

    model = spcv.make_model()
    model.fit(train[FEATURES].values, train[TARGET].values)
    y_true = test[TARGET].values
    predictions = model.predict(test[FEATURES].values)
    baseline_r2 = float(r2_score(y_true, predictions))

    shap_values = shap.TreeExplainer(model).shap_values(test[FEATURES])
    rng = np.random.default_rng(SEED)
    permutation_rows = []
    for feature in FEATURES:
        drops = []
        for _ in range(40):
            permuted = test[FEATURES].copy()
            permuted[feature] = rng.permutation(permuted[feature].values)
            drops.append(baseline_r2 - float(model.score(permuted.values, y_true)))
        permutation_rows.append(
            {
                "feature": feature,
                "permutation_delta_r2": float(np.mean(drops)),
                "permutation_sd": float(np.std(drops, ddof=1)),
            }
        )

    importance = pd.DataFrame(
        {
            "feature": FEATURES,
            "mdi": model.feature_importances_,
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        }
    ).merge(pd.DataFrame(permutation_rows), on="feature")
    for metric in ("mdi", "mean_abs_shap", "permutation_delta_r2"):
        importance[f"{metric}_rank"] = importance[metric].rank(
            ascending=False, method="min"
        ).astype(int)

    rho, _ = spearmanr(
        importance["mean_abs_shap_rank"], importance["permutation_delta_r2_rank"]
    )
    metrics = {
        "subset": "United States",
        "n_total": len(us),
        "n_sites": int(us["site_id"].nunique()),
        "n_train": len(train),
        "n_test": len(test),
        "split": "GroupShuffleSplit by site_id, test_size=0.2, random_state=25",
        "random_state": SEED,
        "n_estimators": 300,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
        "r2_test": baseline_r2,
        "rmse_test": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "mae_test": float(mean_absolute_error(y_true, predictions)),
        "spearman_test": float(spearmanr(y_true, predictions).statistic),
        "importance_rank_spearman_shap_vs_permutation": float(rho),
        "permutation_repeats": 40,
    }

    importance.to_csv(RESULTS / "feature_importance.csv", index=False)
    pd.DataFrame(
        {
            "core_id": test["core_id"].values,
            "site_id": test["site_id"].values,
            "observed": y_true,
            "predicted": predictions,
        }
    ).to_csv(RESULTS / "test_predictions.csv", index=False)
    pd.DataFrame(shap_values, columns=[f"shap_{name}" for name in FEATURES]).to_csv(
        RESULTS / "test_shap_values.csv", index=False
    )
    (RESULTS / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))
    print(f"Saved model-validation outputs to {RESULTS}")


if __name__ == "__main__":
    main()
