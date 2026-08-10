from __future__ import annotations

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
DATA = BASE / "restored_tables" / "ccn_analysis_restored.csv"
OUT = BASE / "model_artifacts"
OUT.mkdir(exist_ok=True)

TARGET = "soc_density_proxy"
FEATURES = ["mean_bulk_density", "mean_fraction_carbon", "latitude", "longitude", "elevation", "depth_bottom", "n_layers"]
GROUP_COL = "study_id"


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def make_dataframe() -> pd.DataFrame:
    df = pd.read_csv(DATA, low_memory=False)
    if TARGET not in df.columns:
        raise RuntimeError(f"Missing target column {TARGET}")
    needed = [TARGET, GROUP_COL] + FEATURES
    df = df[needed].copy()
    for c in needed:
        if c != GROUP_COL:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[TARGET, GROUP_COL]).copy()
    return df


def evaluate_group_split(df: pd.DataFrame):
    X = df[FEATURES]
    y = df[TARGET]
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(
            n_estimators=800,
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=2,
        )),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    cv = GroupKFold(n_splits=min(5, groups_train.nunique()))
    cv_rows = []
    for fold, (tr, va) in enumerate(cv.split(X_train, y_train, groups_train), start=1):
        fold_model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("rf", RandomForestRegressor(
                n_estimators=800,
                random_state=42,
                n_jobs=-1,
                min_samples_leaf=2,
            )),
        ])
        fold_model.fit(X_train.iloc[tr], y_train.iloc[tr])
        va_pred = fold_model.predict(X_train.iloc[va])
        cv_rows.append({
            "fold": fold,
            "r2": float(r2_score(y_train.iloc[va], va_pred)),
            "rmse": rmse(y_train.iloc[va], va_pred),
            "mae": float(mean_absolute_error(y_train.iloc[va], va_pred)),
            "n_val": int(len(va)),
        })

    metrics = {
        "target": TARGET,
        "n_samples": int(len(df)),
        "test_r2": float(r2_score(y_test, pred)),
        "test_rmse": rmse(y_test, pred),
        "test_mae": float(mean_absolute_error(y_test, pred)),
        "cv": cv_rows,
    }

    return model, metrics, X_train, y_train, X_test, y_test, pred


def shap_summary(model, X_train: pd.DataFrame, X_test: pd.DataFrame):
    import shap

    imputed_train = pd.DataFrame(
        model.named_steps["imputer"].transform(X_train),
        columns=FEATURES,
        index=X_train.index,
    )
    imputed_test = pd.DataFrame(
        model.named_steps["imputer"].transform(X_test),
        columns=FEATURES,
        index=X_test.index,
    )
    rf = model.named_steps["rf"]
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(imputed_test)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_df = pd.DataFrame(shap_values, columns=FEATURES, index=imputed_test.index)
    mean_abs = shap_df.abs().mean().sort_values(ascending=False)
    importance = mean_abs.reset_index()
    importance.columns = ["feature", "mean_abs_shap"]
    importance.to_csv(OUT / "baseline_shap_importance.csv", index=False)
    shap_df.to_csv(OUT / "baseline_shap_values.csv", index=False)
    imputed_test.to_csv(OUT / "baseline_test_features_imputed.csv", index=False)
    return {
        "mean_abs_shap": importance.to_dict(orient="records"),
        "test_rows": int(len(imputed_test)),
    }


def main():
    df = make_dataframe()
    model, metrics, X_train, y_train, X_test, y_test, pred = evaluate_group_split(df)
    joblib.dump(model, OUT / "baseline_rf_model.joblib")

    pred_out = X_test.copy()
    pred_out[TARGET] = y_test.values
    pred_out["prediction"] = pred
    pred_out.to_csv(OUT / "baseline_test_predictions.csv", index=False)

    shap_info = shap_summary(model, X_train, X_test)

    summary = {
        "metrics": metrics,
        "features": FEATURES,
        "shap": shap_info,
    }
    (OUT / "baseline_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
