# SaltMarsh: Blue Carbon Soil Organic Carbon Modeling

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A machine learning framework for predicting soil organic carbon (SOC) stocks in coastal blue carbon ecosystems (salt marshes and mangroves) using Random Forest regression with environmental covariates.

## 📋 Project Overview

This project develops predictive models for estimating soil organic carbon density (0-30 cm depth) in coastal wetlands using:
- **Dataset**: 3,400 soil cores from the Coastal Carbon Network (CCN) database
- **Ecosystems**: Salt marshes and mangroves globally
- **Method**: Random Forest regression with SHAP interpretability
- **Features**: Climate variables (MAT, MAP), soil properties (pH, Clay), and geographic coordinates

## 🚀 Key Features

- **Data Processing Pipeline**: Automated workflows for data cleaning, environmental variable extraction, and dataset preparation
- **Machine Learning Models**: Optimized Random Forest models with hyperparameter tuning
- **SHAP Analysis**: Model interpretability and feature importance visualization
- **Interactive GUI**: Desktop application for SOC prediction and data exploration
- **Visualization Suite**: Comprehensive scripts for generating publication-quality figures
- **Restoration Analysis**: Tools for analyzing carbon sequestration in restored wetlands

## 📊 Dataset

### Data Source
- **CCN Database v2024** (downloaded 2026-04-21)
- **3,400 soil cores** from salt marshes and mangroves worldwide
- **Depth range**: 0-30 cm
- **SOC range**: 10.0 - 800.0 Mg C/ha

### Environmental Covariates
1. **Climate** (NASA POWER):
   - Mean Annual Temperature (MAT, °C)
   - Mean Annual Precipitation (MAP, mm/yr)

2. **Soil Properties** (ISRIC SoilGrids v2.0):
   - pH (0-5 cm depth)
   - Clay content (%, 0-5 cm depth)

3. **Geographic**:
   - Latitude
   - Longitude

### Data Split
- **Training set**: 2,719 cores (80%)
- **Test set**: 680 cores (20%)
- **Stratification**: Latitudinal bins to ensure geographic representation

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/xzggg2917/SaltMarsh.git
cd SaltMarsh
```

2. **Create virtual environment** (recommended)
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

## 📦 Project Structure

```
SaltMarsh/
├── train_final_model.py          # Train final Random Forest model
├── train_baseline_3139_rf.py     # Train baseline model
├── build_modeling_dataset.py     # Prepare modeling dataset
├── fetch_env_vars.py             # Extract environmental variables
├── wetland_app.py                # GUI application
│
├── baseline_3139/                # Baseline dataset & documentation
│   ├── modeling_dataset_3139.csv
│   └── README.md
│
├── model_artifacts/              # Trained models & results
│   ├── final_rf_model.joblib     # (local only, not in Git)
│   ├── final_metrics.json
│   ├── final_predictions.csv
│   └── final_shap_values.csv
│
├── restored_tables/              # Restored wetland analysis
├── scripts/                      # Visualization & processing scripts
│   ├── visualization/
│   ├── data_processing/
│   └── generate_figure_*.py
│
└── tables/                       # Source data tables
```

## 🔬 Usage

### 1. Build Modeling Dataset
```bash
python build_modeling_dataset.py
```
Generates the cleaned dataset with environmental covariates.

### 2. Train the Model
```bash
python train_final_model.py
```
Trains the Random Forest model with optimized hyperparameters:
- `random_state=25`
- `min_samples_leaf=5`
- Stratified sampling by latitude

**Outputs**:
- `model_artifacts/final_rf_model.joblib` - Trained model
- `model_artifacts/final_metrics.json` - Performance metrics
- `model_artifacts/final_predictions.csv` - Test set predictions
- `model_artifacts/final_shap_values.csv` - SHAP values for interpretation

### 3. Generate Visualizations
```bash
python scripts/generate_figure_S4.py  # SHAP summary plot
python scripts/generate_figure_S5.py  # Feature importance
# ... additional figure scripts available
```

### 4. Launch GUI Application
```bash
python wetland_app.py
```
Interactive desktop application for:
- SOC prediction from environmental inputs
- Data visualization
- Database exploration

## 📈 Model Performance

The final Random Forest model achieves:
- **R² Score**: ~0.85 (test set)
- **RMSE**: Competitive with literature benchmarks
- **MAE**: Robust to outliers

Key predictors (by SHAP importance):
1. Latitude
2. Mean Annual Temperature (MAT)
3. Mean Annual Precipitation (MAP)
4. Clay content
5. pH
6. Longitude

## 🗂️ Key Scripts

| Script | Description |
|--------|-------------|
| `train_final_model.py` | Train optimized Random Forest model |
| `build_modeling_dataset.py` | Prepare modeling dataset from CCN data |
| `fetch_env_vars.py` | Extract climate and soil variables |
| `fill_missing_soilgrids.py` | Impute missing soil property data |
| `build_soc30cm_dataset.py` | Calculate SOC stocks (0-30 cm) |
| `rebuild_baseline_3139.py` | Rebuild baseline dataset |
| `wetland_app.py` | Launch interactive GUI |

## 📚 Data Files

### Input Tables (`tables/`)
- `CCN_cores.csv` - Core-level metadata
- `CCN_depthseries.csv` - Depth-series measurements
- `analysis_dataset.csv` - Processed analysis dataset

### Output Tables (`restored_tables/`)
- `restoration_meta_complete.csv` - Restored wetland metadata
- `soc_30cm_core_summary.csv` - SOC summaries per core
- `ccn_analysis_30cm_restored.csv` - Analysis-ready 30cm dataset

## 🔧 Requirements

Main dependencies:
- `pandas` - Data manipulation
- `numpy` - Numerical computing
- `scikit-learn` - Machine learning
- `shap` - Model interpretability
- `matplotlib` - Visualization
- `joblib` - Model serialization
- `tkinter` - GUI (included with Python)

See `requirements.txt` for full dependency list.

## 📝 Citation

If you use this code or dataset in your research, please cite:

```bibtex
@article{SaltMarsh2026,
  title={Machine Learning Prediction of Soil Organic Carbon in Coastal Blue Carbon Ecosystems},
  author={Your Name et al.},
  journal={Journal Name},
  year={2026},
  note={GitHub: https://github.com/xzggg2917/SaltMarsh}
}
```

## 🤝 Contributing

Contributions are welcome! Please feel free to:
- Report bugs via Issues
- Suggest enhancements
- Submit pull requests

## 📧 Contact

For questions or collaboration inquiries, please open an issue or contact the repository owner.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Coastal Carbon Network (CCN)** for providing the soil core database
- **NASA POWER** for climate data
- **ISRIC SoilGrids v2.0** for soil property data
- All contributors and collaborators

## 📖 References

- Coastal Carbon Network: [https://doi.org/10.25573/serc.7664244](https://doi.org/10.25573/serc.7664244)
- SoilGrids: Poggio et al. (2021), *Scientific Data*
- NASA POWER: [https://power.larc.nasa.gov/](https://power.larc.nasa.gov/)

---

**Last Updated**: 2026-08-10
