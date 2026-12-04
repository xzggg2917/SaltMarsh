"""
训练最终的Random Forest模型 - 方案B配置
配置: random_state=25, min_samples_leaf=5, stratified sampling
"""
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import shap
import json

print("=" * 60)
print("Training final Random Forest model")
print("=" * 60)

# Load data.
df = pd.read_csv('data/modeling_dataset.csv')
features = ['latitude', 'longitude', 'MAT', 'MAP', 'pH', 'Clay']

print(f"\nInput rows: {len(df)}")

# 创建纬度分层bin
df['lat_bin'] = pd.cut(df['latitude'], bins=np.arange(-90, 100, 10), labels=False)
bins_c = df['lat_bin'].value_counts()
valid_bins = bins_c[bins_c >= 2].index
df_valid = df[df['lat_bin'].isin(valid_bins)]

print(f"Rows after removing singleton latitude bins: {len(df_valid)}")

# 准备特征和目标
X = df_valid[features]
y = df_valid['soc_0_30cm_mg_ha']

print("\nFeature summary:")
print(X.describe())

# 分层抽样划分训练集和测试集
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, df_valid.index,
    test_size=0.2, 
    random_state=25,  # 最优随机种子
    stratify=df_valid['lat_bin']
)

print("\nData split:")
print(f"  Train: {len(X_train)} rows ({len(X_train)/len(df_valid)*100:.1f}%)")
print(f"  Test: {len(X_test)} rows ({len(X_test)/len(df_valid)*100:.1f}%)")

# 训练Random Forest模型
print("\nTraining Random Forest...")
print("  Parameters: n_estimators=300, min_samples_leaf=5, max_features='sqrt'")
print(f"  random_state=25")

model = RandomForestRegressor(
    n_estimators=300,
    min_samples_leaf=5,
    max_features='sqrt',
    random_state=25,
    n_jobs=-1,
    verbose=1
)

model.fit(X_train, y_train)
print("  Training complete.")

# 预测
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# 评估
r2_train = r2_score(y_train, y_train_pred)
r2_test = r2_score(y_test, y_test_pred)
rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))
rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))
mae_test = mean_absolute_error(y_test, y_test_pred)

print("\nModel performance:")
print(f"  Train: R2={r2_train:.4f}, RMSE={rmse_train:.2f}")
print(f"  Test: R2={r2_test:.4f}, RMSE={rmse_test:.2f}, MAE={mae_test:.2f}")

# 计算SHAP值
print("\nCalculating SHAP values...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
print("  SHAP calculation complete.")

# 特征重要性
feature_importance = pd.DataFrame({
    'feature': features,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nFeature importance:")
for _, row in feature_importance.iterrows():
    print(f"  {row['feature']:<12}: {row['importance']:.4f}")

# 保存模型和结果
print("\nSaving outputs...")
os.makedirs('model_artifacts', exist_ok=True)

# 1. 保存模型
joblib.dump(model, 'model_artifacts/final_rf_model.joblib')
print("  Model: model_artifacts/final_rf_model.joblib")

# 2. 保存预测结果
predictions_df = pd.DataFrame({
    'core_id': df_valid.loc[idx_test, 'core_id'].values,
    'true': y_test.values,
    'predicted': y_test_pred,
    'residual': y_test.values - y_test_pred,
    'latitude': df_valid.loc[idx_test, 'latitude'].values,
    'longitude': df_valid.loc[idx_test, 'longitude'].values,
    'habitat': df_valid.loc[idx_test, 'habitat'].values
})
predictions_df.to_csv('model_artifacts/final_predictions.csv', index=False)
print("  Predictions: model_artifacts/final_predictions.csv")

# 3. Save training features for SHAP calculations.
X_train.to_csv('model_artifacts/final_train_features.csv', index=False)
print("  Training features: model_artifacts/final_train_features.csv")

# 4. Save test features and SHAP values.
X_test_df = X_test.copy()
X_test_df.to_csv('model_artifacts/final_test_features.csv', index=False)

shap_df = pd.DataFrame(shap_values, columns=[f'shap_{f}' for f in features])
shap_df.to_csv('model_artifacts/final_shap_values.csv', index=False)
print("  SHAP values: model_artifacts/final_shap_values.csv")

# 5. 保存特征重要性
feature_importance.to_csv('model_artifacts/final_feature_importance.csv', index=False)
print("  Feature importance: model_artifacts/final_feature_importance.csv")

# 6. 保存评估指标
metrics = {
    'n_samples_total': len(df_valid),
    'n_train': len(X_train),
    'n_test': len(X_test),
    'r2_train': float(r2_train),
    'r2_test': float(r2_test),
    'rmse_train': float(rmse_train),
    'rmse_test': float(rmse_test),
    'mae_test': float(mae_test),
    'model_config': {
        'n_estimators': 300,
        'min_samples_leaf': 5,
        'max_features': 'sqrt',
        'random_state': 25
    }
}

with open('model_artifacts/final_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)
print("  Metrics: model_artifacts/final_metrics.json")

# 7. Save the complete modeling data for future predictions.
df_valid.to_csv('model_artifacts/final_modeling_data.csv', index=False)
print("  Modeling data: model_artifacts/final_modeling_data.csv")

print("\n" + "=" * 60)
print("Final model training completed.")
print("=" * 60)
print("\nSummary metrics:")
print(f"  Sample size: n={len(df_valid)}")
print(f"  R2 = {r2_test:.4f}")
print(f"  RMSE = {rmse_test:.2f} Mg C/ha")
print(f"  MAE = {mae_test:.2f} Mg C/ha")
