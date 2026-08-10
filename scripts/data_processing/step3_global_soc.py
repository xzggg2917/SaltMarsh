import pandas as pd
from sklearn.impute import KNNImputer

print("开始执行全球数据集终极扩容清洗与聚合...")

# 1. 读取全球数据
cores = pd.read_csv('CCN_cores.csv', low_memory=False)
depth = pd.read_csv('CCN_depthseries.csv', low_memory=False)
print(f"原始 cores 行数：{len(cores)}，depth 行数：{len(depth)}")

# 2. 兼容不同经纬度列名
lat_col = 'core_latitude' if 'core_latitude' in cores.columns else 'latitude'
lon_col = 'core_longitude' if 'core_longitude' in cores.columns else 'longitude'
cores_clean = cores[['core_id', lat_col, lon_col, 'habitat']].copy()

# 3. 筛选全球盐沼数据
cores_clean['habitat'] = cores_clean['habitat'].astype(str).str.lower()
salt_marsh_cores = cores_clean[cores_clean['habitat'].str.contains('marsh', na=False)]
print(f"筛选盐沼后 cores 行数：{len(salt_marsh_cores)}")

# 4. 兼容不同碳列名
carbon_col = 'fraction_organic_carbon' if 'fraction_organic_carbon' in depth.columns else 'fraction_carbon'
depth_clean = depth[['core_id', 'depth_min', 'depth_max', 'dry_bulk_density', carbon_col]].copy()

# 5. 合并
merged_df = pd.merge(salt_marsh_cores, depth_clean, on='core_id', how='inner')

# 6. 清理无经纬度或无碳含量的行
merged_df = merged_df.dropna(subset=[lat_col, lon_col, carbon_col])
print(f"清理缺失经纬度/碳含量后：{len(merged_df)} 条切片")

# 7. KNN 插补缺失容重
print("正在使用 KNN 算法科学插补缺失的土壤容重...")
imputer = KNNImputer(n_neighbors=5)
merged_df[['dry_bulk_density', carbon_col]] = imputer.fit_transform(
    merged_df[['dry_bulk_density', carbon_col]]
)

# 8. 计算每层切片碳密度 (Mg C / ha)
merged_df['thickness_cm'] = merged_df['depth_max'] - merged_df['depth_min']
merged_df['slice_SOC_Density'] = (
    merged_df[carbon_col] * merged_df['dry_bulk_density'] * merged_df['thickness_cm'] * 100
)

# 9. 按站点聚合
aggregated_df = merged_df.groupby('core_id').agg(
    Latitude=(lat_col, 'mean'),
    Longitude=(lon_col, 'mean'),
    SOC_Density=('slice_SOC_Density', 'sum')
).reset_index()

# 10. 筛除异常值（保留合理盐沼碳密度范围 10~800 Mg C/ha）
before = len(aggregated_df)
aggregated_df = aggregated_df[
    (aggregated_df['SOC_Density'] > 10) & (aggregated_df['SOC_Density'] < 800)
]
print(f"异常值筛除：{before} -> {len(aggregated_df)} 个站点")

# 11. 重命名
aggregated_df.rename(columns={'core_id': 'Sample_ID'}, inplace=True)

# 12. 导出
output_filename = 'final_global_soc_base.csv'
aggregated_df.to_csv(output_filename, index=False)

print(f"\n扩容大功告成！最终保住了 {len(aggregated_df)} 个全球独立站点的真实碳密度数据。")
print(f"数据已保存为：{output_filename}")
print(aggregated_df.head())
