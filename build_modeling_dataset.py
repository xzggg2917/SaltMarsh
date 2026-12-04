"""Assemble the core-level dataset used by the Random Forest model."""

from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
DATA_DIR.mkdir(exist_ok=True)

# 1. Load core-level SOC data.
baseline = pd.read_csv(DATA_DIR / "source_cores.csv")
print(f"[1] Baseline数据: {len(baseline):,} cores")

# 2. 读取环境变量数据
env = pd.read_csv(BASE / "env_outputs" / "ccn_cores_with_env.csv", low_memory=False)
print(f"[2] 环境数据: {len(env):,} cores")

# 3. Select model predictors.
env_vars = env[['core_id', 'MAT', 'MAP', 'pH', 'Clay']].copy()

# 4. 合并
modeling = baseline.merge(env_vars, on='core_id', how='left')
print(f"[3] 合并后: {len(modeling):,} rows")

# 5. 去重（以core_id为准）
modeling = modeling.drop_duplicates(subset='core_id', keep='first')
print(f"[4] 去重后: {len(modeling):,} cores")

# 6. 检查缺失值
print(f"\n[5] 环境变量缺失检查:")
for var in ['MAT', 'MAP', 'pH', 'Clay']:
    missing = modeling[var].isna().sum()
    print(f"  {var}: {missing} 缺失 ({missing/len(modeling)*100:.2f}%)")

# 7. 过滤掉有缺失值的core（如果有）
modeling_complete = modeling.dropna(subset=['MAT', 'MAP', 'pH', 'Clay'])
print(f"\n[6] 移除缺失值后: {len(modeling_complete):,} cores")

# 8. 重新排列列顺序，把建模变量放前面
model_cols = ['core_id', 'study_id', 'site_id', 'habitat', 'country',
              'latitude', 'longitude', 'MAT', 'MAP', 'pH', 'Clay',
              'soc_0_30cm_mg_ha', 'bd_mean', 'carbon_pct_mean', 
              'elevation', 'n_intervals', 'study_year']

modeling_final = modeling_complete[model_cols].copy()

# 9. 数据描述统计
print(f"\n[7] 最终建模数据集统计:")
print(f"  总样本数: {len(modeling_final):,} cores")
print(f"\n  SOC 0-30cm (Mg C/ha):")
print(modeling_final['soc_0_30cm_mg_ha'].describe().round(2).to_string())
print(f"\n  环境变量范围:")
for var in ['MAT', 'MAP', 'pH', 'Clay']:
    print(f"  {var}: {modeling_final[var].min():.2f} ~ {modeling_final[var].max():.2f}")

# 10. 导出
output_file = DATA_DIR / "modeling_dataset.csv"
modeling_final.to_csv(output_file, index=False)
print(f"\n✓ 已保存: {output_file}")
