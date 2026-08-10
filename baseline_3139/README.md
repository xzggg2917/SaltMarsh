# Baseline Dataset for Blue Carbon Machine Learning Model

## Data Source
- CCN database v2024
- Download date: 2026-04-21
- Original tables: CCN_cores.csv, CCN_depthseries.csv

## Filtering Criteria
1. habitat = marsh OR mangrove
2. latitude / longitude not null
3. study_year < 2025 (exclude unpublished studies during manuscript preparation)
4. depth_min < 30 cm
5. dry_bulk_density not null
6. fraction_carbon not null (or converted from fraction_organic_matter × 0.58)
7. SOC 0-30cm within range [10.0, 800.0] Mg C/ha

## Dataset Summary
- **Raw CCN cores**: 3,399 cores (salt marsh + mangrove)
- **modeling_dataset_3139.csv**: 3,400 cores (with environmental covariates)
- **After stratified sampling** (removing single-sample bins): 3,399 cores
- **Final model training**: 
  - Training set: 2,719 cores (80%)
  - Test set: 680 cores (20%)
  - Total: 3,399 cores

## Generation Time
2026-07-23 08:41:36

Last updated: 2026-08-10


## 建模数据集

### modeling_dataset_3139.csv
- **样本数**: 3,400 cores
- **变量数**: 17 列

**随机森林建模变量（论文表5）**：
1. latitude (纬度)
2. longitude (经度)
3. MAT (年均温, °C) - NASA POWER
4. MAP (年降水量, mm/yr) - NASA POWER
5. pH (土壤pH, 0-5cm) - ISRIC SoilGrids v2.0
6. Clay (黏粒含量, %, 0-5cm) - ISRIC SoilGrids v2.0

**响应变量**：
- soc_0_30cm_mg_ha (SOC密度, Mg C/ha, 0-30cm深度)

**其他变量**：
- core_id, study_id, site_id, habitat, country
- bd_mean (平均容重, g/cm³)
- carbon_pct_mean (平均碳含量, %)
- elevation (海拔, m)
- n_intervals (分层数)
- study_year (研究年份)

**数据完整性**：
- 所有建模变量无缺失值
- 所有cores有完整的环境协变量数据
- 符合论文表5的数据要求

**生成时间**: 2026-07-23 08:53:45
