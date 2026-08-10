"""
Figure S6: SHAP Summary Plot (beeswarm plot)
Nature风格，高分辨率
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Nature风格配置
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 13
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.dpi'] = 300

# 加载数据
shap_df = pd.read_csv('model_artifacts/final_shap_values.csv')
features_df = pd.read_csv('model_artifacts/final_test_features.csv')
features = ['latitude', 'longitude', 'MAT', 'MAP', 'pH', 'Clay']

print(f"绘制SHAP Summary Plot...")

# 计算特征重要性排序
importance_order = []
for feat in features:
    col_name = f'shap_{feat}'
    mean_abs_shap = np.abs(shap_df[col_name]).mean()
    importance_order.append((feat, mean_abs_shap))

importance_order = sorted(importance_order, key=lambda x: x[1], reverse=True)
sorted_features = [f[0] for f in importance_order]

# 特征标签
feature_labels = {
    'longitude': 'Longitude',
    'latitude': 'Latitude',
    'MAT': 'MAT',
    'pH': 'pH',
    'MAP': 'MAP',
    'Clay': 'Clay content'
}

# 创建图形
fig, ax = plt.subplots(figsize=(8, 5))

# Nature配色：蓝-红渐变（低值蓝色，高值红色）
cmap = LinearSegmentedColormap.from_list('shap', ['#3B4CC0', '#7896D8', '#DDDDDD', '#F09079', '#C22B2B'])

# 为每个特征绘制beeswarm
for i, feat in enumerate(sorted_features):
    shap_col = f'shap_{feat}'
    shap_vals = shap_df[shap_col].values
    feat_vals = features_df[feat].values
    
    # 标准化特征值到0-1（用于颜色映射）
    feat_normalized = (feat_vals - feat_vals.min()) / (feat_vals.max() - feat_vals.min() + 1e-8)
    
    # 添加抖动以避免点重叠
    y_pos = np.ones(len(shap_vals)) * i
    np.random.seed(42)
    jitter = np.random.normal(0, 0.05, len(shap_vals))
    y_pos += jitter
    
    # 绘制散点
    scatter = ax.scatter(
        shap_vals, y_pos,
        c=feat_normalized,
        cmap=cmap,
        alpha=0.6,
        s=10,
        edgecolors='none',
        rasterized=True,
        vmin=0, vmax=1
    )

# 设置y轴
ax.set_yticks(range(len(sorted_features)))
ax.set_yticklabels([feature_labels[f] for f in sorted_features], fontweight='bold')

# 设置x轴
ax.set_xlabel('SHAP value (impact on model output)', fontweight='bold', fontsize=13)
ax.axvline(x=0, color='gray', linestyle='-', linewidth=1, zorder=0)

# 美化边框
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(1.5)
ax.spines['bottom'].set_linewidth(1.5)
ax.tick_params(direction='out', length=5, width=1.5)

# 添加颜色条
cbar = plt.colorbar(scatter, ax=ax, pad=0.02, aspect=30)
cbar.set_label('Feature value\n(low ← → high)', fontweight='bold', fontsize=11)
cbar.ax.tick_params(labelsize=10, length=3, width=1)
cbar.outline.set_linewidth(1.5)

# 网格
ax.grid(axis='x', alpha=0.3, linestyle='--', linewidth=0.5, zorder=0)
ax.set_axisbelow(True)

plt.tight_layout()

# 保存高分辨率图片
output_file = 'figures_combined/S6_shap_summary.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print(f"\n✅ 图片已保存: {output_file}")

# 同时保存PDF
output_pdf = 'figures_combined/S6_shap_summary.pdf'
plt.savefig(output_pdf, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print(f"✅ PDF已保存: {output_pdf}")

plt.close()

print(f"\n特征顺序（按重要性）:")
for i, (feat, imp) in enumerate(importance_order, 1):
    print(f"  {i}. {feature_labels[feat]}: {imp:.2f}")
