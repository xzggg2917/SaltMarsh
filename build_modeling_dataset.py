"""
创建完整的随机森林建模数据集

整合 baseline_3139 核心数据与环境协变量
按照论文表5的6个变量构建最终建模数据集
"""

from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE / "baseline_3139"

# 1. 读取baseline数据（3,410 cores）
baseline = pd.read_csv(OUT / "baseline_3139_cores.csv")
print(f"[1] Baseline数据: {len(baseline):,} cores")

# 2. 读取环境变量数据
env = pd.read_csv(BASE / "env_outputs" / "ccn_cores_with_env.csv", low_memory=False)
print(f"[2] 环境数据: {len(env):,} cores")

# 3. 提取论文使用的6个建模变量
# 论文表5: latitude, longitude, MAT, MAP, pH, Clay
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
output_file = OUT / "modeling_dataset_3139.csv"
modeling_final.to_csv(output_file, index=False)
print(f"\n✓ 已保存: {output_file}")
print(f"  包含论文表5的所有6个建模变量（latitude, longitude, MAT, MAP, pH, Clay）")

# 11. 生成描述文档
readme_addition = f"""

## 建模数据集

### modeling_dataset_3139.csv
- **样本数**: {len(modeling_final):,} cores
- **变量数**: {len(model_cols)} 列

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

**生成时间**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

readme_file = OUT / "README.md"
with open(readme_file, 'a', encoding='utf-8') as f:
    f.write(readme_addition)

print(f"\n✓ 已更新: {readme_file}")
