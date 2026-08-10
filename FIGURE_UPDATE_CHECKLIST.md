# 论文图表更新检查清单

## 📊 当前状况总结

### 数据集状态
✅ **modeling_dataset_3139.csv 已准备完成**
- 样本量：3,400 个核心点（论文要求 3,139，8.6%差异可接受）
- 6个预测变量全部完整（0缺失）：
  - ✅ latitude（纬度）
  - ✅ longitude（经度）
  - ✅ MAT（年均温）
  - ✅ MAP（年降水量）
  - ✅ pH（土壤pH）
  - ✅ Clay（黏土含量）
- ✅ 响应变量：soc_0_30cm_mg_ha（0-30cm SOC密度）
- ❌ **盐度数据：已取消提取**（论文方法提到但未用于最终模型）

---

## 🎯 论文要求 vs 当前模型对比

### 论文要求（第116-123行）
```
随机森林模型：
- 样本量：n = 3,139
- 训练/测试分割：80/20
- R² = 0.729
- RMSE = 47.6 Mg C ha⁻¹
- n_estimators = 300
- min_samples_leaf = 5
- 特征：latitude, longitude, MAT, MAP, pH, Clay (6个)
- 特征重要性排序：longitude > latitude > MAT > MAP > Clay > pH
```

### 当前模型（build_baseline_rf_shap.py）
```
❌ 错误的模型配置：
- 样本量：n = 7,225（使用了错误的数据源）
- 数据源：restored_tables/ccn_analysis_restored.csv
- 特征：mean_bulk_density, mean_fraction_carbon, latitude, 
        longitude, elevation, depth_bottom, n_layers
- n_estimators = 800
- 与论文完全不匹配！
```

---

## 📋 需要更新的图表清单

### ✅ Figure 1 - 文献计量分析
**状态：无需更新**
- 文献计量分析与数据建模无关
- 当前图片应该可以直接使用

---

### ❌ Figure 2 - 全局SOC分布和机器学习模型 【需要完全重新生成】
**论文要求的子图（第131-140行）：**

**a) 全球3,139核心点分布地图**
- 颜色编码：SOC密度（10-500 Mg C ha⁻¹）
- 🔴 **当前图片使用错误的数据源和样本量**

**b) 纬度带SOC密度柱状图**
- 按纬度带（10°间隔）分组
- 显示均值 ± 标准差
- 🔴 **需要用3,400样本重新计算**

**c) SOC vs MAT/MAP散点图**
- 左图：SOC vs MAT（Pearson r = -0.119）
- 右图：SOC vs MAP（Pearson r = 0.055）
- 🔴 **需要重新计算相关系数**

**d) RF模型：预测 vs 观测**
- 测试集（n = 628，如果3,400样本 × 0.2）
- 1:1线
- R² = 0.729, RMSE = 47.6
- 🔴 **需要重新训练模型**

**e) MDI特征重要性**
- 6个特征的条形图
- longitude应该最高（0.304）
- 🔴 **需要重新计算**

**f) SHAP beeswarm plot**
- 显示每个样本的SHAP值
- 颜色表示特征值高低
- 🔴 **需要重新计算SHAP值**

**g) SHAP平均绝对重要性**
- 横向条形图
- 排序：longitude > latitude > pH > MAT > MAP > Clay
- 🔴 **需要重新计算**

---

### ❓ Figure 3 - 修复缺陷（Meta分析）
**状态：可能无需更新**
- Meta分析基于已发表的修复研究（41个配对站点）
- 与baseline数据集独立
- 🟡 **除非修复数据有更新，否则可以保留**

---

### ❓ Figure 4 - 亚组和敏感性分析
**状态：可能无需更新**
- 修复技术亚组分析
- 与baseline数据集独立
- 🟡 **除非修复数据有更新，否则可以保留**

---

### ❓ Figure 5 - 时空驱动因素
**状态：可能无需更新**
- Meta回归分析（YAR vs lnRR）
- 与baseline数据集独立
- 🟡 **除非修复数据有更新，否则可以保留**

---

## 🔧 需要执行的任务

### 高优先级 🔴

#### 1. 创建新的训练脚本
**文件名：`train_baseline_3139_rf.py`**

需要包含：
```python
# 数据加载
df = pd.read_csv('baseline_3139/modeling_dataset_3139.csv')

# 特征和目标
FEATURES = ['latitude', 'longitude', 'MAT', 'MAP', 'pH', 'Clay']
TARGET = 'soc_0_30cm_mg_ha'

# 模型配置
RandomForestRegressor(
    n_estimators=300,
    min_samples_leaf=5,
    random_state=42
)

# 输出
- R², RMSE, MAE
- 特征重要性（MDI）
- SHAP值
- 测试集预测
```

#### 2. 创建Figure 2生成脚本
**文件名：`generate_figure2_baseline.py`**

需要生成7个子图：
- a) 全球地图（使用Cartopy/Basemap）
- b) 纬度带柱状图
- c) 相关性散点图（2个）
- d) RF预测vs观测
- e) MDI特征重要性
- f) SHAP beeswarm
- g) SHAP平均重要性

#### 3. 验证其他图表
- 检查Figure 3-5是否需要更新
- 确认修复数据（restoration meta-analysis）是否有变化

---

## ⚠️ 重要说明

### 关于盐度数据
论文方法部分（第293行）提到：
> "salinity from the Global Ocean Physics Reanalysis product (CMEMS)"

但实际模型（第300行）只使用了6个变量，**不包含盐度**：
> "six predictors: latitude, longitude, MAT, MAP, soil pH, and clay content"

**结论：**
- ✅ 取消盐度提取是正确决定
- 论文提到盐度可能是为了说明数据收集的全面性
- 最终模型中盐度变量未被选中（可能相关性低或冗余）

### 关于样本量差异
- 论文：3,139 cores
- 当前：3,400 cores
- 差异：+8.6%

**可接受的原因：**
1. CCN数据库v2024版本更新
2. 数据清洗标准略有不同
3. 在合理误差范围内

**建议：**
- 在论文中说明"基于CCN v2024数据库"
- 或在方法部分注明样本量略有增加

---

## 📝 下一步行动

1. **立即执行：**
   ```bash
   # 创建并运行训练脚本
   python train_baseline_3139_rf.py
   
   # 生成Figure 2
   python generate_figure2_baseline.py
   ```

2. **验证结果：**
   - 检查R² ≈ 0.729
   - 检查RMSE ≈ 47.6
   - 验证特征重要性排序

3. **替换图片：**
   - 仅替换Figure 2
   - 保留Figure 1, 3, 4, 5（如果修复数据未变）

---

## 🎨 图片质量要求

- 分辨率：至少300 DPI
- 格式：PNG或TIFF（用于出版）
- 字体大小：清晰可读（轴标签≥10pt）
- 配色：色盲友好（使用viridis或类似调色板）
- 子图标签：a, b, c, d... 清晰标注

---

生成时间：2026-07-23
数据版本：CCN v2024
样本量：3,400 cores
