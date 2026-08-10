"""
Figure S9: SHAP特征重要性 (mean absolute SHAP values)
Nature风格，高分辨率
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Nature风格配置
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 13
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 11
plt.rcParams['figure.dpi'] = 300

# 加载SHAP值
shap_df = pd.read_csv('model_artifacts/final_shap_values.csv')
features = ['latitude', 'longitude', 'MAT', 'MAP', 'pH', 'Clay']

print(f"计算SHAP特征重要性...")

# 计算每个特征SHAP值的平均绝对值
shap_importance = []
for feat in features:
    col_name = f'shap_{feat}'
    mean_abs_shap = np.abs(shap_df[col_name]).mean()
    shap_importance.append({
        'feature': feat,
        'mean_abs_shap': mean_abs_shap
    })

importance_df = pd.DataFrame(shap_importance)
importance_df = importance_df.sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)

print(importance_df)

# 特征标签
feature_labels = {
    'longitude': 'Longitude',
    'latitude': 'Latitude',
    'MAT': 'MAT',
    'pH': 'pH',
    'MAP': 'MAP',
    'Clay': 'Clay content'
}

importance_df['label'] = importance_df['feature'].map(feature_labels)

# Nature配色：红色系（SHAP常用红色）
colors = plt.cm.Reds(np.linspace(0.5, 0.9, len(importance_df)))

# 创建图形
fig, ax = plt.subplots(figsize=(7, 5))

# 水平柱状图
bars = ax.barh(
    range(len(importance_df)),
    importance_df['mean_abs_shap'],
    color=colors,
    edgecolor='#C22B2B',
    linewidth=1.5,
    alpha=0.85
)

# 设置y轴标签
ax.set_yticks(range(len(importance_df)))
ax.set_yticklabels(importance_df['label'], fontweight='bold')

# 设置x轴
ax.set_xlabel('mean(|SHAP value|)', fontweight='bold', fontsize=13)
ax.set_xlim(0, max(importance_df['mean_abs_shap']) * 1.15)

# 在柱状图上添加数值
for i, (idx, row) in enumerate(importance_df.iterrows()):
    ax.text(
        row['mean_abs_shap'] + 0.5,
        i,
        f"{row['mean_abs_shap']:.1f}",
        va='center',
        ha='left',
        fontsize=11,
        fontweight='bold',
        color='#C22B2B'
    )

# 美化边框
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(1.5)
ax.spines['bottom'].set_linewidth(1.5)
ax.tick_params(direction='out', length=5, width=1.5)

# 添加网格
ax.grid(axis='x', alpha=0.3, linestyle='--', linewidth=0.5)
ax.set_axisbelow(True)

# 反转y轴，让最重要的在顶部
ax.invert_yaxis()

plt.tight_layout()

# 保存高分辨率图片
output_file = 'figures_combined/S9_shap_importance.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print(f"\n✅ 图片已保存: {output_file}")

# 同时保存PDF
output_pdf = 'figures_combined/S9_shap_importance.pdf'
plt.savefig(output_pdf, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print(f"✅ PDF已保存: {output_pdf}")

plt.close()

print(f"\n总SHAP重要性: {importance_df['mean_abs_shap'].sum():.2f}")
print(f"前3个特征贡献: {importance_df.head(3)['mean_abs_shap'].sum() / importance_df['mean_abs_shap'].sum():.2%}")
