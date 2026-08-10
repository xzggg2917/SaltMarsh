"""
Figure S10: Random Forest特征重要性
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

# 加载特征重要性
importance_df = pd.read_csv('model_artifacts/final_feature_importance.csv')

print(f"绘制RF特征重要性...")
print(importance_df)

# 特征中文名映射（如果需要显示中文）
feature_labels = {
    'longitude': 'Longitude',
    'latitude': 'Latitude',
    'MAT': 'MAT',
    'pH': 'pH',
    'MAP': 'MAP',
    'Clay': 'Clay content'
}

importance_df['label'] = importance_df['feature'].map(feature_labels)

# Nature配色：渐变蓝色
colors = plt.cm.Blues(np.linspace(0.5, 0.9, len(importance_df)))

# 创建图形
fig, ax = plt.subplots(figsize=(7, 5))

# 水平柱状图
bars = ax.barh(
    range(len(importance_df)),
    importance_df['importance'],
    color=colors,
    edgecolor='#2C5F8D',
    linewidth=1.5,
    alpha=0.85
)

# 设置y轴标签
ax.set_yticks(range(len(importance_df)))
ax.set_yticklabels(importance_df['label'], fontweight='bold')

# 设置x轴
ax.set_xlabel('Feature Importance', fontweight='bold', fontsize=13)
ax.set_xlim(0, max(importance_df['importance']) * 1.15)

# 在柱状图上添加数值
for i, (idx, row) in enumerate(importance_df.iterrows()):
    ax.text(
        row['importance'] + 0.005,
        i,
        f"{row['importance']:.3f}",
        va='center',
        ha='left',
        fontsize=11,
        fontweight='bold',
        color='#2C5F8D'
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
output_file = 'figures_combined/S10_rf_feature_importance.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print(f"\n✅ 图片已保存: {output_file}")

# 同时保存PDF
output_pdf = 'figures_combined/S10_rf_feature_importance.pdf'
plt.savefig(output_pdf, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print(f"✅ PDF已保存: {output_pdf}")

plt.close()

print(f"\n特征重要性总和: {importance_df['importance'].sum():.4f}")
print(f"前3个特征贡献: {importance_df.head(3)['importance'].sum():.2%}")
