import pandas as pd

print("开始执行第二步：计算碳密度并聚合样本...")

# 1. 读取第一步数据
df = pd.read_csv('step1_clean_salt_marsh.csv')
print(f"原始数据：{len(df)} 条切片记录")

# 2. 剔除容重缺失的行
df_clean = df.dropna(subset=['Bulk_Density']).copy()
print(f"剔除容重缺失后：{len(df_clean)} 条切片记录")

# 3. 计算每个切片的碳密度 (单位：Mg C / ha)
# 公式：SOC密度 = 碳含量 * 容重 * 厚度(cm) * 100
df_clean['thickness_cm'] = df_clean['horizon_max'] - df_clean['horizon_min']
df_clean['slice_SOC_Density'] = df_clean['Carbon_Fraction'] * df_clean['Bulk_Density'] * df_clean['thickness_cm'] * 100

# 4. 按 Sample_ID 聚合
aggregated_df = df_clean.groupby('Sample_ID').agg(
    Latitude=('Latitude', 'mean'),
    Longitude=('Longitude', 'mean'),
    Total_SOC_Density=('slice_SOC_Density', 'sum')
).reset_index()

# 5. 规范化列名
aggregated_df.rename(columns={'Total_SOC_Density': 'SOC_Density'}, inplace=True)

# 6. 保存结果
output_filename = 'step2_aggregated_soc.csv'
aggregated_df.to_csv(output_filename, index=False)

print(f"聚合完成！最终得到 {len(aggregated_df)} 个独立站点的真实碳密度。")
print(f"文件已保存为：{output_filename}")
print(aggregated_df.head())
