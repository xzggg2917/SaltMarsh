# SaltMarsh SOC Modeling

Source code for preparing coastal-wetland soil data and training Random Forest
models to estimate 0–30 cm soil organic carbon density.

## Code

- `build_soc30cm_dataset.py` and `scripts/data_processing/`: prepare core-level
  SOC data.
- `fetch_env_vars.py`, `build_final_covariates.py`, and
  `fill_missing_soilgrids.py`: retrieve and prepare environmental predictors.
- `build_modeling_dataset.py`: assemble the model input table.
- `train_final_model.py`: train the Random Forest model and calculate feature
  importance.
- `scripts/modeling/global_spatial_validation.py`: compare global validation
  schemes.
- `scripts/modeling/us_scalability.py` and
  `scripts/modeling/us_validation_metrics.py`: evaluate US-only validation
  and learning curves.
- `scripts/modeling/us_site_holdout_feature_importance.py`: calculate MDI,
  SHAP, and permutation importance on the fixed site-independent US test set.

## Local inputs

The curated model input is provided as `data/modeling_dataset.csv`. It contains
the core-level predictors and SOC target required to rerun model training;
provenance and field definitions are in `data/README.md`.

## Run

```bash
python -m pip install -r requirements.txt
python train_final_model.py
python scripts/modeling/global_spatial_validation.py
python scripts/modeling/us_scalability.py
python scripts/modeling/us_validation_metrics.py
python scripts/modeling/us_site_holdout_feature_importance.py
```

Training metrics, predictions, SHAP values, validation summaries, and fitted
models are written to `model_artifacts/`, which is excluded from version
control. The validation scripts use the included 3,399-core dataset directly.
The optional raw-data preparation scripts require their source datasets and
environmental rasters to be supplied separately; they are not needed to rerun
the analyses from the included input table.

## Requirements

Python 3.10 or newer. Install the packages imported by the scripts in your
environment before running the relevant pipeline.
