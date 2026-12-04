# Model input data

`modeling_dataset.csv` is the curated, core-level input used to reproduce the
Random Forest training run. It contains 3,399 rows, the six model predictors,
the SOC target, and core identifiers/metadata.

## Fields used by the model

| Field | Description |
|---|---|
| `latitude` | Core latitude in degrees |
| `longitude` | Core longitude in degrees |
| `MAT` | Mean annual temperature feature in the stored source scale |
| `MAP` | Mean annual precipitation |
| `pH` | Soil pH |
| `Clay` | Clay content (%) |
| `soc_0_30cm_mg_ha` | SOC density from 0 to 30 cm (Mg C ha⁻¹), prediction target |
| `core_id` | Core identifier |
| `study_id`, `site_id` | Study and site identifiers |
| `habitat`, `country` | Habitat and country metadata |
| `bd_mean`, `carbon_pct_mean` | Core-level bulk-density and carbon-content summaries |
| `elevation` | Elevation metadata, where available |
| `n_intervals` | Number of depth intervals used |
| `study_year` | Study year |
| `lat_bin` | Latitude-bin field; the training script recalculates bins |

In the supplied modeling dataset, `MAT` is stored at one-tenth of its °C value
(for example, 1.64 represents approximately 16.4 °C). Multiply by 10 when
reporting MAT in °C; do not rescale it for model training, which uses the
stored values. The covariate-preparation script divides sampled BIO1 by 10, so
verify the source raster's native scale before rebuilding this input.

The core data are derived from the Coastal Carbon Network database, version
2024 (Holmquist et al., EDI Repository, DOI:
[10.25573/serc.21565554](https://doi.org/10.25573/serc.21565554)). Environmental
covariates are from WorldClim v2.1 and SoilGrids 250 m v2.0. The source records
and covariates are distributed under CC BY 4.0. Please retain source
attribution and license information when redistributing the derived input.

The full source-data preparation pipeline is not required for model training.
The supplied CSV is the input to `train_final_model.py`.
