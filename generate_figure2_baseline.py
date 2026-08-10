"""
生成Figure 2: 全局SOC分布和机器学习模型
包含7个子图 (a-g)
"""
from __future__ import annotations

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "baseline_3139" / "modeling_dataset_3139.csv"
PRED_PATH = BASE / "model_artifacts" / "baseline_3139_predictions.csv"
FI_PATH = BASE / "model_artifacts" / "baseline_3139_feature_importance.csv"
SHAP_PATH = BASE / "model_artifacts" / "baseline_3139_shap_values.csv"
SHAP_IMP_PATH = BASE / "model_artifacts" / "baseline_3139_shap_importance.csv"
OUT_DIR = BASE / "figures_combined"
OUT_DIR.mkdir(exist_ok=True)


def load_data():
    """加载所有必需数据"""
    df = pd.read_csv(DATA_PATH)
    pred_df = pd.read_csv(PRED_PATH)
    fi_df = pd.read_csv(FI_PATH)
    
    # 尝试加载SHAP数据
    shap_values = None
    shap_importance = None
    if SHAP_PATH.exists():
        shap_values = pd.read_csv(SHAP_PATH)
        shap_importance = pd.read_csv(SHAP_IMP_PATH)
    
    return df, pred_df, fi_df, shap_values, shap_importance


def create_figure():
    """创建Figure 2的7个子图"""
    fig = plt.figure(figsize=(16, 20))
    gs = GridSpec(4, 2, figure=fig, hspace=0.3, wspace=0.25,
                  top=0.96, bottom=0.04, left=0.08, right=0.95)
    
    print("[1/7] 加载数据...")
    df, pred_df, fi_df, shap_values, shap_importance = load_data()
    
    # a) 全球分布地图
    print("[2/7] 绘制全球分布地图 (a)...")
    ax_map = fig.add_subplot(gs[0, :])
    plot_global_map(ax_map, df)
    ax_map.text(-0.05, 1.05, 'a', transform=ax_map.transAxes,
                fontsize=14, fontweight='bold', va='top', ha='right')
    
    # b) 纬度带SOC密度
    print("[3/7] 绘制纬度带SOC密度 (b)...")
    ax_lat = fig.add_subplot(gs[1, 0])
    plot_latitudinal_soc(ax_lat, df)
    ax_lat.text(-0.15, 1.05, 'b', transform=ax_lat.transAxes,
                fontsize=14, fontweight='bold', va='top', ha='right')
    
    # c) SOC vs MAT/MAP
    print("[4/7] 绘制SOC vs MAT/MAP (c)...")
    ax_mat = fig.add_subplot(gs[1, 1])
    plot_soc_climate(ax_mat, df)
    ax_mat.text(-0.15, 1.05, 'c', transform=ax_mat.transAxes,
                fontsize=14, fontweight='bold', va='top', ha='right')
    
    # d) RF模型预测vs观测
    print("[5/7] 绘制RF模型预测vs观测 (d)...")
    ax_rf = fig.add_subplot(gs[2, 0])
    plot_rf_predictions(ax_rf, pred_df)
    ax_rf.text(-0.15, 1.05, 'd', transform=ax_rf.transAxes,
                fontsize=14, fontweight='bold', va='top', ha='right')
    
    # e) MDI特征重要性
    print("[6/7] 绘制MDI特征重要性 (e)...")
    ax_fi = fig.add_subplot(gs[2, 1])
    plot_feature_importance(ax_fi, fi_df)
    ax_fi.text(-0.15, 1.05, 'e', transform=ax_fi.transAxes,
                fontsize=14, fontweight='bold', va='top', ha='right')
    
    # f) SHAP beeswarm (如果有SHAP数据)
    if shap_values is not None:
        print("[7/7] 绘制SHAP beeswarm (f)...")
        ax_shap_bee = fig.add_subplot(gs[3, 0])
        plot_shap_beeswarm(ax_shap_bee, shap_values, pred_df)
        ax_shap_bee.text(-0.15, 1.05, 'f', transform=ax_shap_bee.transAxes,
                         fontsize=14, fontweight='bold', va='top', ha='right')
        
        # g) SHAP平均绝对重要性
        ax_shap_imp = fig.add_subplot(gs[3, 1])
        plot_shap_importance(ax_shap_imp, shap_importance)
        ax_shap_imp.text(-0.15, 1.05, 'g', transform=ax_shap_imp.transAxes,
                         fontsize=14, fontweight='bold', va='top', ha='right')
    else:
        print("[7/7] ⚠️  跳过SHAP图 (f, g) - 未找到SHAP数据")
    
    # 保存
    out_path = OUT_DIR / "Figure2_global_SOC_ML_NEW.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Figure 2 已保存: {out_path}")
    
    return fig


def plot_global_map(ax, df):
    """子图a: 全球3,400核心点分布地图（简化版）"""
    # 绘制世界地图轮廓（简化）
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_aspect('equal')
    
    # 添加网格
    ax.grid(True, linestyle='--', alpha=0.3, color='gray')
    
    # 绘制陆地边界（简化矩形）
    ax.axhline(0, color='gray', linewidth=0.5, alpha=0.5)
    ax.axvline(0, color='gray', linewidth=0.5, alpha=0.5)
    
    # 绘制核心点
    soc_values = df['soc_0_30cm_mg_ha'].values
    soc_clipped = np.clip(soc_values, 10, 500)  # 论文使用10-500范围
    
    scatter = ax.scatter(
        df['longitude'], df['latitude'],
        c=soc_clipped, cmap='YlOrRd', s=20, alpha=0.7,
        vmin=10, vmax=500,
        edgecolors='black', linewidth=0.2
    )
    
    # 颜色条
    cbar = plt.colorbar(scatter, ax=ax, orientation='horizontal',
                        pad=0.08, shrink=0.6, aspect=30)
    cbar.set_label('SOC Density (Mg C ha⁻¹)', fontsize=10)
    
    ax.set_xlabel('Longitude (°)', fontsize=10)
    ax.set_ylabel('Latitude (°)', fontsize=10)
    ax.set_title(f'Global Salt Marsh & Mangrove SOC Distribution\n(n = {len(df):,} cores)',
                 fontsize=11, fontweight='bold', pad=10)
    
    # 添加主要陆地轮廓标注
    ax.text(-100, 40, 'North\nAmerica', ha='center', va='center', fontsize=8, alpha=0.3)
    ax.text(-60, -20, 'South\nAmerica', ha='center', va='center', fontsize=8, alpha=0.3)
    ax.text(15, 20, 'Africa', ha='center', va='center', fontsize=8, alpha=0.3)
    ax.text(90, 30, 'Asia', ha='center', va='center', fontsize=8, alpha=0.3)
    ax.text(135, -25, 'Australia', ha='center', va='center', fontsize=8, alpha=0.3)


def plot_latitudinal_soc(ax, df):
    """子图b: 纬度带SOC密度柱状图"""
    # 创建纬度带
    df['lat_band'] = pd.cut(df['latitude'], 
                             bins=[-90, -60, -30, 0, 30, 60, 90],
                             labels=['60-90°S', '30-60°S', '0-30°S', 
                                    '0-30°N', '30-60°N', '60-90°N'])
    
    # 计算统计量
    stats = df.groupby('lat_band')['soc_0_30cm_mg_ha'].agg(['mean', 'std', 'count'])
    stats = stats.dropna()
    
    # 绘制柱状图
    x_pos = range(len(stats))
    colors = ['#2166ac', '#67a9cf', '#d1e5f0', '#fddbc7', '#ef8a62', '#b2182b']
    
    bars = ax.bar(x_pos, stats['mean'], yerr=stats['std'], 
                  capsize=5, color=colors[:len(stats)], 
                  alpha=0.8, edgecolor='black', linewidth=0.8)
    
    # 添加样本量标签
    for i, (idx, row) in enumerate(stats.iterrows()):
        ax.text(i, row['mean'] + row['std'] + 10, f"n={int(row['count'])}", 
                ha='center', va='bottom', fontsize=8)
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels(stats.index, rotation=0, ha='center')
    ax.set_ylabel('SOC Density (Mg C ha⁻¹)', fontsize=10)
    ax.set_xlabel('Latitude Band', fontsize=10)
    ax.set_title('Latitudinal SOC Density Pattern', fontsize=11, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 添加全球均值线
    global_mean = df['soc_0_30cm_mg_ha'].mean()
    ax.axhline(global_mean, color='red', linestyle='--', linewidth=1.5, 
               label=f'Global mean ({global_mean:.1f})')
    ax.legend(loc='upper right', fontsize=8)


def plot_soc_climate(ax, df):
    """子图c: SOC vs MAT和MAP"""
    # 创建子图
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    gs_sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=ax.get_subplotspec(), wspace=0.3)
    
    # 移除原始ax
    ax.remove()
    
    # MAT
    ax_mat = plt.gcf().add_subplot(gs_sub[0])
    scatter_mat = ax_mat.scatter(df['MAT'], df['soc_0_30cm_mg_ha'], 
                                  s=10, alpha=0.3, c='#4575b4', edgecolors='none')
    
    # 计算相关系数
    corr_mat = df[['MAT', 'soc_0_30cm_mg_ha']].corr().iloc[0, 1]
    
    # 拟合线
    z_mat = np.polyfit(df['MAT'], df['soc_0_30cm_mg_ha'], 1)
    p_mat = np.poly1d(z_mat)
    x_mat = np.linspace(df['MAT'].min(), df['MAT'].max(), 100)
    ax_mat.plot(x_mat, p_mat(x_mat), 'r--', linewidth=2, alpha=0.8)
    
    ax_mat.set_xlabel('Mean Annual Temperature (°C)', fontsize=9)
    ax_mat.set_ylabel('SOC Density (Mg C ha⁻¹)', fontsize=9)
    ax_mat.text(0.05, 0.95, f'Pearson r = {corr_mat:.3f}', 
                transform=ax_mat.transAxes, fontsize=9, va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    ax_mat.grid(alpha=0.3, linestyle='--')
    
    # MAP
    ax_map = plt.gcf().add_subplot(gs_sub[1])
    scatter_map = ax_map.scatter(df['MAP'], df['soc_0_30cm_mg_ha'], 
                                  s=10, alpha=0.3, c='#d73027', edgecolors='none')
    
    corr_map = df[['MAP', 'soc_0_30cm_mg_ha']].corr().iloc[0, 1]
    z_map = np.polyfit(df['MAP'], df['soc_0_30cm_mg_ha'], 1)
    p_map = np.poly1d(z_map)
    x_map = np.linspace(df['MAP'].min(), df['MAP'].max(), 100)
    ax_map.plot(x_map, p_map(x_map), 'r--', linewidth=2, alpha=0.8)
    
    ax_map.set_xlabel('Mean Annual Precipitation (mm)', fontsize=9)
    ax_map.set_ylabel('SOC Density (Mg C ha⁻¹)', fontsize=9)
    ax_map.text(0.05, 0.95, f'Pearson r = {corr_map:.3f}', 
                transform=ax_map.transAxes, fontsize=9, va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    ax_map.grid(alpha=0.3, linestyle='--')


def plot_rf_predictions(ax, pred_df):
    """子图d: RF模型预测vs观测"""
    from sklearn.metrics import r2_score, mean_squared_error
    
    obs = pred_df['observed']
    pred = pred_df['predicted']
    
    r2 = r2_score(obs, pred)
    rmse = np.sqrt(mean_squared_error(obs, pred))
    
    # 散点图
    ax.scatter(obs, pred, s=15, alpha=0.5, c='#4575b4', edgecolors='none')
    
    # 1:1线
    min_val = min(obs.min(), pred.min())
    max_val = max(obs.max(), pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, 
            label='1:1 line')
    
    ax.set_xlabel('Observed SOC (Mg C ha⁻¹)', fontsize=10)
    ax.set_ylabel('Predicted SOC (Mg C ha⁻¹)', fontsize=10)
    ax.set_title('Random Forest Model Performance', fontsize=11, fontweight='bold')
    
    # 添加性能指标
    textstr = f'R² = {r2:.3f}\nRMSE = {rmse:.1f} Mg C ha⁻¹\nn = {len(obs):,}'
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=9, 
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_aspect('equal', adjustable='box')


def plot_feature_importance(ax, fi_df):
    """子图e: MDI特征重要性"""
    # 按重要性排序
    fi_sorted = fi_df.sort_values('importance', ascending=True)
    
    colors = ['#d73027', '#fc8d59', '#fee08b', '#d9ef8b', '#91bfdb', '#4575b4']
    
    bars = ax.barh(range(len(fi_sorted)), fi_sorted['importance'], 
                    color=colors[:len(fi_sorted)], alpha=0.8, edgecolor='black', linewidth=0.8)
    
    ax.set_yticks(range(len(fi_sorted)))
    ax.set_yticklabels(fi_sorted['feature'])
    ax.set_xlabel('Feature Importance (Mean Decrease Impurity)', fontsize=10)
    ax.set_title('Random Forest Feature Importance', fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # 添加数值标签
    for i, val in enumerate(fi_sorted['importance']):
        ax.text(val + 0.01, i, f'{val:.3f}', va='center', fontsize=8)


def plot_shap_beeswarm(ax, shap_values, pred_df):
    """子图f: SHAP beeswarm plot"""
    try:
        import shap
        
        # 获取特征值
        features = pred_df[['latitude', 'longitude', 'MAT', 'MAP', 'pH', 'Clay']]
        
        # SHAP beeswarm
        shap.summary_plot(shap_values.values, features, show=False, 
                          plot_type='dot', ax=ax)
        ax.set_title('SHAP Feature Impact on SOC Predictions', fontsize=11, fontweight='bold')
        
    except ImportError:
        ax.text(0.5, 0.5, 'SHAP package not installed', 
                transform=ax.transAxes, ha='center', va='center', fontsize=12)


def plot_shap_importance(ax, shap_importance):
    """子图g: SHAP平均绝对重要性"""
    # 按重要性排序
    shap_sorted = shap_importance.sort_values('mean_abs_shap', ascending=True)
    
    colors = ['#d73027', '#fc8d59', '#fee08b', '#d9ef8b', '#91bfdb', '#4575b4']
    
    bars = ax.barh(range(len(shap_sorted)), shap_sorted['mean_abs_shap'], 
                    color=colors[:len(shap_sorted)], alpha=0.8, edgecolor='black', linewidth=0.8)
    
    ax.set_yticks(range(len(shap_sorted)))
    ax.set_yticklabels(shap_sorted['feature'])
    ax.set_xlabel('Mean |SHAP value| (average impact on model output)', fontsize=10)
    ax.set_title('SHAP Mean Absolute Feature Importance', fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # 添加数值标签
    for i, val in enumerate(shap_sorted['mean_abs_shap']):
        ax.text(val + 0.5, i, f'{val:.2f}', va='center', fontsize=8)


if __name__ == "__main__":
    print("=" * 70)
    print("生成 Figure 2: 全局SOC分布和机器学习模型")
    print("=" * 70)
    
    try:
        fig = create_figure()
        print("\n✓ 图表生成完成！")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
