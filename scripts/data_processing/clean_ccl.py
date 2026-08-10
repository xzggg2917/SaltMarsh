import pandas as pd
import numpy as np

print("开始清洗 CCL 数据...")

# 1. 读取原始数据 (低内存模式关闭防止类型警告)
cores = pd.read_csv('CCN_cores.csv', low_memory=False)
# 推荐使用 standardized 表，因为 CCL 官方对这里的单位做过统一标准化
depth = pd.read_csv('CCN_standardized_depthseries.csv', low_memory=False)

# 2. 从 cores 表中提取我们需要的经纬度和生境信息
cores_clean = cores[['core_id', 'latitude', 'longitude', 'habitat']].copy()

# 将 habitat 统一转为小写，并筛选出盐沼 (salt marsh / marsh)
cores_clean['habitat'] = cores_clean['habitat'].astype(str).str.lower()
salt_marsh_cores = cores_clean[cores_clean['habitat'].str.contains('marsh', na=False)]

# 3. 从 depth 表中提取容重和碳数据
carbon_col = 'fraction_organic_carbon' if 'fraction_organic_carbon' in depth.columns else 'fraction_carbon'
depth_clean = depth[['core_id', 'horizon_min', 'horizon_max', 'dry_bulk_density', carbon_col]].copy()

# 4. 合并数据：把经纬度和碳数据拼在一起
merged_df = pd.merge(salt_marsh_cores, depth_clean, on='core_id', how='inner')

# 5. 清理缺失值：把没有经纬度，或者没有碳数据的废弃行删掉
merged_df = merged_df.dropna(subset=['latitude', 'longitude', carbon_col])

# 6. 重命名列
merged_df.rename(columns={
    'core_id': 'Sample_ID',
    'latitude': 'Latitude',
    'longitude': 'Longitude',
    'dry_bulk_density': 'Bulk_Density',
    carbon_col: 'Carbon_Fraction'
}, inplace=True)

# 7. 导出干净的底表
output_filename = 'step1_clean_salt_marsh.csv'
merged_df.to_csv(output_filename, index=False)

print(f"清洗完成！共保留了 {len(merged_df)} 条有效数据。")
print(f"文件已保存为：{output_filename}")
print(merged_df.head())
