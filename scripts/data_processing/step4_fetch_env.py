import pandas as pd
import requests
import time
from tqdm import tqdm
import os
from sklearn.impute import KNNImputer

print("启动 NASA 与 ISRIC 全球生态数据自动抓取引擎...")

# 1. 读取 3139 条真实数据
checkpoint_file = 'step3_environmental_data_checkpoint.csv'
if os.path.exists(checkpoint_file):
    print("检测到中断记录，正在继续上次的抓取...")
    df = pd.read_csv(checkpoint_file)
else:
    df = pd.read_csv('final_global_soc_base.csv')
    df['MAT'] = None
    df['MAP'] = None
    df['pH'] = None
    df['Clay_Content'] = None

total = len(df)
print(f"共 {total} 个站点待处理")

# 2. 逐行抓取
for index, row in tqdm(df.iterrows(), total=total, desc="API 请求进度"):

    # 断点续传：已有数据则跳过
    if pd.notnull(row['MAT']) and pd.notnull(row['pH']):
        continue

    lat = round(row['Latitude'], 4)
    lon = round(row['Longitude'], 4)

    try:
        # --- NASA POWER API：年均温 & 年降水 ---
        nasa_url = (
            f"https://power.larc.nasa.gov/api/temporal/climatology/point"
            f"?parameters=T2M,PRECTOTCORR&community=RE"
            f"&longitude={lon}&latitude={lat}&format=JSON"
        )
        nasa_resp = requests.get(nasa_url, timeout=15).json()
        mat = nasa_resp['properties']['parameter']['T2M']['ANN']
        daily_precip = nasa_resp['properties']['parameter']['PRECTOTCORR']['ANN']
        map_annual = daily_precip * 365 if daily_precip > -90 else None

        if mat > -90:
            df.at[index, 'MAT'] = round(mat, 2)
            df.at[index, 'MAP'] = round(map_annual, 2) if map_annual else None
    except Exception:
        pass

    try:
        # --- ISRIC SoilGrids API：pH & 黏粒含量 ---
        soil_url = (
            f"https://rest.isric.org/soilgrids/v2.0/properties/query"
            f"?lon={lon}&lat={lat}&property=clay&property=phh2o&depth=0-5cm"
        )
        soil_resp = requests.get(soil_url, timeout=15).json()
        layers = soil_resp['properties']['layers']
        for layer in layers:
            mean_val = layer['depths'][0]['values'].get('mean')
            if mean_val is not None:
                if layer['name'] == 'clay':
                    df.at[index, 'Clay_Content'] = round(mean_val / 10, 2)
                elif layer['name'] == 'phh2o':
                    df.at[index, 'pH'] = round(mean_val / 10, 2)
    except Exception:
        pass

    # 礼貌延时
    time.sleep(0.4)

    # 每 50 条自动保存
    if index % 50 == 0:
        df.to_csv(checkpoint_file, index=False)

# 3. 保存原始抓取结果
df.to_csv(checkpoint_file, index=False)
print("原始抓取完成，开始 KNN 补全剩余空缺...")

# 4. KNN 补全少数未抓到的点（如坐标落在海洋）
cols_to_impute = ['MAT', 'MAP', 'pH', 'Clay_Content']
imputer = KNNImputer(n_neighbors=5)
df[cols_to_impute] = imputer.fit_transform(df[cols_to_impute])

# 5. 保存最终大表
output_file = 'step3_FINAL_dataset_ready_for_ML.csv'
df.to_csv(output_file, index=False)

filled = df[cols_to_impute].notna().all(axis=1).sum()
print(f"\n完成！{len(df)} 个全球站点多源环境数据已集结。")
print(f"已保存为：{output_file}")
print(df[['Sample_ID', 'Latitude', 'Longitude', 'SOC_Density', 'MAT', 'MAP', 'pH', 'Clay_Content']].head())
