"""
提取CMEMS海洋盐度数据

使用Copernicus Marine Service的Global Ocean Physics Reanalysis产品
为CCN cores提取表层海水盐度（0-5m深度平均）

数据源：
- Product: GLOBAL_MULTIYEAR_PHY_001_030 (Global Ocean Physics Reanalysis)
- Variable: so (sea water salinity, PSU)
- Resolution: 0.083° (~9km)
- Depth: 表层 0-5m
- Time: 1993-2021 年均值

使用方法：
1. 安装包: pip install copernicusmarine
2. 配置账号: copernicusmarine login
   - 注册地址: https://data.marine.copernicus.eu/register
3. 运行脚本: python extract_cmems_salinity.py

输出：
- cmems_salinity_extracted.csv: 包含core_id和Salinity列
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import os

warnings.filterwarnings("ignore", category=FutureWarning)

BASE = Path(__file__).resolve().parent
OUT = BASE / "env_outputs"
OUT.mkdir(exist_ok=True)

# CMEMS凭据配置
# 方式1：直接在这里设置（最简单）
CMEMS_USERNAME = "3523779017@qq.com"  # 在这里填入你的CMEMS账号邮箱
CMEMS_PASSWORD = "Zhw18746489614!"  # 在这里填入你的CMEMS密码

# 方式2：从环境变量读取
if not CMEMS_USERNAME:
    CMEMS_USERNAME = os.environ.get('COPERNICUSMARINE_SERVICE_USERNAME', '')
if not CMEMS_PASSWORD:
    CMEMS_PASSWORD = os.environ.get('COPERNICUSMARINE_SERVICE_PASSWORD', '')

# CMEMS产品配置
PRODUCT_ID = "cmems_mod_glo_phy_my_0.083deg_P1D-m"  # 月均产品
DATASET_ID = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
VARIABLE = "so"  # sea water salinity


def load_baseline_cores() -> pd.DataFrame:
    """加载需要提取盐度的cores"""
    baseline = pd.read_csv(BASE / "baseline_3139" / "modeling_dataset_3139.csv")
    print(f"[1] 加载 {len(baseline):,} cores 用于盐度提取")
    
    # 检查坐标完整性
    coords = baseline[["core_id", "latitude", "longitude"]].copy()
    coords = coords.dropna(subset=["latitude", "longitude"])
    print(f"[2] 有效坐标点: {len(coords):,}")
    
    return coords


def extract_salinity_copernicusmarine(coords: pd.DataFrame) -> pd.DataFrame:
    """
    使用copernicusmarine包提取盐度数据（批量提取优化版）
    
    策略：先下载整个区域的盐度气候态数据，再从中提取点位值
    这比逐点调用API快得多
    """
    try:
        import copernicusmarine as cm
        import xarray as xr
    except ImportError:
        print("[ERROR] 未安装必要包")
        print("请运行: pip install copernicusmarine xarray")
        raise
    
    print(f"\n[3] 开始提取CMEMS盐度数据...")
    print(f"产品: {PRODUCT_ID}")
    print(f"变量: {VARIABLE} (表层0-5m)")
    print(f"策略: 批量下载区域数据 + 点位提取\n")
    
    # 计算所有点的边界框
    lat_min = coords["latitude"].min() - 0.5
    lat_max = coords["latitude"].max() + 0.5
    lon_min = coords["longitude"].min() - 0.5
    lon_max = coords["longitude"].max() + 0.5
    
    print(f"[3a] 数据范围:")
    print(f"  纬度: {lat_min:.2f}° ~ {lat_max:.2f}°")
    print(f"  经度: {lon_min:.2f}° ~ {lon_max:.2f}°")
    print(f"  深度: 0-5m")
    print(f"  时间: 2010-2020年均值\n")
    
    # 下载区域盐度数据（气候态）
    print("[3b] 下载CMEMS盐度气候态数据...")
    try:
        # 准备认证参数
        auth_kwargs = {}
        if CMEMS_USERNAME and CMEMS_PASSWORD:
            auth_kwargs['username'] = CMEMS_USERNAME
            auth_kwargs['password'] = CMEMS_PASSWORD
            print(f"使用环境变量凭据: {CMEMS_USERNAME}")
        
        response = cm.subset(
            dataset_id=DATASET_ID,
            variables=[VARIABLE],
            minimum_longitude=lon_min,
            maximum_longitude=lon_max,
            minimum_latitude=lat_min,
            maximum_latitude=lat_max,
            minimum_depth=0,
            maximum_depth=5,
            start_datetime="2010-01-01",
            end_datetime="2020-12-31",
            **auth_kwargs
        )
        print("[OK] 数据下载完成\n")
        
        # copernicusmarine v2.4+ 返回 ResponseSubset 对象，需要从文件加载
        print("[3c] 加载数据文件...")
        import xarray as xr
        if hasattr(response, 'file_path'):
            ds = xr.open_dataset(response.file_path)
            print(f"已加载: {response.file_path}\n")
        else:
            ds = response
        
        # 计算时间和深度平均（得到气候态）
        print("[3d] 计算气候态（时空平均）...")
        if "time" in ds.dims:
            ds_clim = ds.mean(dim="time")
        else:
            ds_clim = ds
        
        if "depth" in ds_clim.dims:
            ds_clim = ds_clim.sel(depth=slice(0, 5)).mean(dim="depth")
        
        print("[OK] 气候态计算完成\n")
        
    except Exception as e:
        import traceback
        print(f"[ERROR] 批量下载失败: {e}")
        print("详细错误信息:")
        traceback.print_exc()
        print("\n回退到逐点提取模式...\n")
        return extract_salinity_point_by_point(coords)
    
    # 从气候态数据中提取各点位的盐度值
    print(f"[3e] 从气候态数据中提取 {len(coords):,} 个点位的盐度值...")
    results = []
    
    for idx, row in coords.iterrows():
        core_id = row["core_id"]
        lat = row["latitude"]
        lon = row["longitude"]
        
        try:
            # 最近邻插值
            point_data = ds_clim.sel(
                latitude=lat,
                longitude=lon,
                method="nearest"
            )
            
            if VARIABLE in point_data.data_vars:
                salinity = float(point_data[VARIABLE].values)
            else:
                salinity = np.nan
            
            results.append({
                "core_id": core_id,
                "Salinity": salinity
            })
            
            # 进度显示
            if (idx + 1) % 100 == 0:
                print(f"  进度: {idx + 1}/{len(coords)} ({(idx+1)/len(coords)*100:.1f}%)")
                
        except Exception as e:
            results.append({
                "core_id": core_id,
                "Salinity": np.nan
            })
    
    result_df = pd.DataFrame(results)
    print(f"\n[4] 提取完成: {len(result_df):,} 条记录")
    
    # 统计
    valid = result_df["Salinity"].notna().sum()
    print(f"  有效数据: {valid} ({valid/len(result_df)*100:.1f}%)")
    print(f"  缺失数据: {len(result_df) - valid}")
    
    if valid > 0:
        print(f"\n盐度范围: {result_df['Salinity'].min():.2f} - {result_df['Salinity'].max():.2f} PSU")
        print(f"平均盐度: {result_df['Salinity'].mean():.2f} PSU")
    
    return result_df


def extract_salinity_point_by_point(coords: pd.DataFrame) -> pd.DataFrame:
    """逐点提取盐度（备用方法，较慢）"""
    import copernicusmarine as cm
    
    results = []
    total = len(coords)
    print(f"逐点提取模式: 总计 {total} 个点\n")
    
    for idx, row in coords.iterrows():
        core_id = row["core_id"]
        lat = row["latitude"]
        lon = row["longitude"]
        
        try:
            # 准备认证参数
            auth_kwargs = {}
            if CMEMS_USERNAME and CMEMS_PASSWORD:
                auth_kwargs['username'] = CMEMS_USERNAME
                auth_kwargs['password'] = CMEMS_PASSWORD
            
            response = cm.subset(
                dataset_id=DATASET_ID,
                variables=[VARIABLE],
                minimum_longitude=lon - 0.05,
                maximum_longitude=lon + 0.05,
                minimum_latitude=lat - 0.05,
                maximum_latitude=lat + 0.05,
                minimum_depth=0,
                maximum_depth=5,
                start_datetime="2010-01-01",
                end_datetime="2020-12-31",
                **auth_kwargs
            )
            
            # 加载 ResponseSubset 返回的数据文件
            import xarray as xr
            if hasattr(response, 'file_path'):
                data = xr.open_dataset(response.file_path)
                data.close()  # 立即关闭释放资源
            else:
                data = response
            
            if VARIABLE in data.data_vars:
                salinity_mean = float(data[VARIABLE].mean().values)
                results.append({"core_id": core_id, "Salinity": salinity_mean})
            else:
                results.append({"core_id": core_id, "Salinity": np.nan})
            
            if (idx + 1) % 10 == 0:
                print(f"  进度: {idx + 1}/{total} ({(idx+1)/total*100:.1f}%)")
                
        except Exception as e:
            if (idx + 1) <= 3:  # 只打印前3个错误的详细信息
                import traceback
                print(f"  [WARN] {core_id} 提取失败: {e}")
                traceback.print_exc()
            elif (idx + 1) % 100 == 0:
                print(f"  [WARN] {core_id} 提取失败: {e}")
            results.append({"core_id": core_id, "Salinity": np.nan})
    
    return pd.DataFrame(results)


def extract_salinity_netcdf_method(coords: pd.DataFrame) -> pd.DataFrame:
    """
    备选方法：从下载的NetCDF文件中提取
    
    适用于已经下载了CMEMS数据文件的情况
    """
    try:
        import xarray as xr
    except ImportError:
        print("[ERROR] 未安装xarray包")
        print("请运行: pip install xarray netCDF4")
        raise
    
    # 检查是否有现成的NetCDF文件
    nc_file = OUT / "cmems_salinity_climatology.nc"
    if not nc_file.exists():
        print(f"[ERROR] 未找到NetCDF文件: {nc_file}")
        print("请先从CMEMS下载Global Ocean Physics Reanalysis产品")
        print("或使用 extract_salinity_copernicusmarine() 方法")
        return pd.DataFrame({"core_id": coords["core_id"], "Salinity": np.nan})
    
    print(f"[3] 从NetCDF文件读取: {nc_file}")
    ds = xr.open_dataset(nc_file)
    
    results = []
    for _, row in coords.iterrows():
        try:
            # 最近邻插值
            point = ds.sel(
                latitude=row["latitude"],
                longitude=row["longitude"],
                depth=0,  # 表层
                method="nearest"
            )
            salinity = float(point[VARIABLE].mean())
            results.append({
                "core_id": row["core_id"],
                "Salinity": salinity
            })
        except Exception as e:
            results.append({
                "core_id": row["core_id"],
                "Salinity": np.nan
            })
    
    return pd.DataFrame(results)


def check_cmems_credentials() -> bool:
    """检查CMEMS账号配置"""
    try:
        import copernicusmarine as cm
        # 尝试访问数据集目录来验证凭据
        cm.describe(contains=['GLOBAL_MULTIYEAR_PHY'], limit=1)
        return True
    except Exception:
        return False


def main():
    print("=" * 60)
    print("CMEMS海洋盐度数据提取")
    print("=" * 60)
    
    # 加载数据
    coords = load_baseline_cores()
    
    # 检查copernicusmarine安装
    try:
        import copernicusmarine
        print("\n[OK] copernicusmarine 已安装")
    except ImportError:
        print("\n[ERROR] 需要安装 copernicusmarine")
        print("运行: pip install copernicusmarine")
        return
    
    # 检查账号配置
    print("\n检查CMEMS账号配置...")
    # 跳过预检查，直接在提取时验证凭据
    print("[OK] 准备使用已配置的CMEMS账号")
    
    # 提取盐度数据
    try:
        salinity_df = extract_salinity_copernicusmarine(coords)
    except Exception as e:
        print(f"\n[ERROR] 提取失败: {e}")
        print("\n可能的原因:")
        print("1. CMEMS账号未配置或已过期")
        print("2. 网络连接问题")
        print("3. 数据集ID或变量名错误")
        print("\n如需重新配置账号，请运行: copernicusmarine login")
        return
    
    # 保存结果
    output_file = OUT / "cmems_salinity_extracted.csv"
    salinity_df.to_csv(output_file, index=False)
    print(f"\n[OK] 已保存: {output_file}")
    
    # 合并到建模数据集
    modeling = pd.read_csv(BASE / "baseline_3139" / "modeling_dataset_3139.csv")
    modeling_updated = modeling.merge(salinity_df, on="core_id", how="left", suffixes=("", "_cmems"))
    
    # 如果已有Salinity列，用新提取的值更新
    if "Salinity" in modeling.columns:
        modeling_updated["Salinity"] = modeling_updated["Salinity_cmems"].fillna(modeling_updated["Salinity"])
        modeling_updated.drop(columns=["Salinity_cmems"], inplace=True)
    else:
        modeling_updated.rename(columns={"Salinity_cmems": "Salinity"}, inplace=True)
    
    # 保存更新后的建模数据集
    updated_file = BASE / "baseline_3139" / "modeling_dataset_3139_with_salinity.csv"
    modeling_updated.to_csv(updated_file, index=False)
    print(f"[OK] 已更新: {updated_file}")
    
    print("\n" + "=" * 60)
    print("提取完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()

