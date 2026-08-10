"""
训练论文所需的随机森林模型
基于3,400个核心点的baseline数据集
目标：R² ≈ 0.729, RMSE ≈ 47.6 Mg C ha⁻¹
"""
from __future__ import annotations

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
DATA = BASE / "baseline_3139" / "modeling_dataset_3139.csv"
OUT = BASE / "model_artifacts"
OUT.mkdir(exist_ok=True)

# 论文配置
FEATURES = ['latitude', 'longitude', 'MAT', 'MAP', 'pH', 'Clay']
TARGET = 'soc_0_30cm_mg_ha'
RANDOM_STATE = 42


def rmse(y_true, y_pred):
    """计算RMSE"""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def load_data() -> pd.DataFrame:
    """加载并验证数据"""
    df = pd.read_csv(DATA)
    print(f"[1/6] 数据加载完成: {len(df):,} 个样本")
    
    # 验证必需列存在
    required = FEATURES + [TARGET]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise RuntimeError(f"缺少必需列: {missing}")
    
    # 检查缺失值
    subset_df = df[required].copy()
    n_missing = subset_df.isnull().sum().sum()
    if n_missing > 0:
        print(f"⚠️  警告: 发现 {n_missing} 个缺失值")
        subset_df = subset_df.dropna()
        print(f"   删除缺失后剩余: {len(subset_df):,} 个样本")
    
    print(f"\n特征范围统计:")
    for feat in FEATURES:
        print(f"  {feat:12s}: [{subset_df[feat].min():.2f}, {subset_df[feat].max():.2f}]")
    print(f"  {TARGET:12s}: [{subset_df[TARGET].min():.2f}, {subset_df[TARGET].max():.2f}]")
    
    return subset_df


def train_model(df: pd.DataFrame):
    """训练随机森林模型"""
    X = df[FEATURES]
    y = df[TARGET]
    
    # 80/20分割（论文标准）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=RANDOM_STATE
    )
    
    print(f"\n[2/6] 数据分割完成:")
    print(f"  训练集: {len(X_train):,} 个样本")
    print(f"  测试集: {len(X_test):,} 个样本")
    
    # 训练模型（论文配置）
    print(f"\n[3/6] 开始训练随机森林模型...")
    print(f"  配置: n_estimators=300, min_samples_leaf=5")
    
    model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0
    )
    
    model.fit(X_train, y_train)
    print(f"  ✓ 训练完成")
    
    # 预测
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # 评估
    train_r2 = r2_score(y_train, y_pred_train)
    train_rmse = rmse(y_train, y_pred_train)
    train_mae = mean_absolute_error(y_train, y_pred_train)
    
    test_r2 = r2_score(y_test, y_pred_test)
    test_rmse = rmse(y_test, y_pred_test)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    
    print(f"\n[4/6] 模型性能:")
    print(f"  训练集 - R²: {train_r2:.4f}, RMSE: {train_rmse:.2f}, MAE: {train_mae:.2f}")
    print(f"  测试集 - R²: {test_r2:.4f}, RMSE: {test_rmse:.2f}, MAE: {test_mae:.2f}")
    
    # 论文目标对比
    print(f"\n  📊 与论文目标对比:")
    print(f"     R² 目标=0.729, 实际={test_r2:.3f} {'✓' if abs(test_r2 - 0.729) < 0.1 else '⚠'}")
    print(f"     RMSE 目标=47.6, 实际={test_rmse:.1f} {'✓' if abs(test_rmse - 47.6) < 10 else '⚠'}")
    
    # 特征重要性
    feature_importance = pd.DataFrame({
        'feature': FEATURES,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\n[5/6] 特征重要性 (MDI):")
    for idx, row in feature_importance.iterrows():
        print(f"  {row['feature']:12s}: {row['importance']:.4f}")
    
    # 保存模型
    model_path = OUT / "baseline_3139_rf_model.joblib"
    joblib.dump(model, model_path)
    print(f"\n  ✓ 模型已保存: {model_path}")
    
    # 保存预测结果
    pred_df = X_test.copy()
    pred_df['observed'] = y_test.values
    pred_df['predicted'] = y_pred_test
    pred_df['residual'] = y_test.values - y_pred_test
    pred_path = OUT / "baseline_3139_predictions.csv"
    pred_df.to_csv(pred_path, index=False)
    print(f"  ✓ 预测结果已保存: {pred_path}")
    
    # 保存特征重要性
    importance_path = OUT / "baseline_3139_feature_importance.csv"
    feature_importance.to_csv(importance_path, index=False)
    print(f"  ✓ 特征重要性已保存: {importance_path}")
    
    # 保存评估指标
    metrics = {
        "model": "RandomForestRegressor",
        "n_estimators": 300,
        "min_samples_leaf": 5,
        "random_state": RANDOM_STATE,
        "features": FEATURES,
        "target": TARGET,
        "data": {
            "n_total": int(len(df)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test))
        },
        "performance": {
            "train": {
                "r2": float(train_r2),
                "rmse": float(train_rmse),
                "mae": float(train_mae)
            },
            "test": {
                "r2": float(test_r2),
                "rmse": float(test_rmse),
                "mae": float(test_mae)
            }
        },
        "feature_importance": feature_importance.to_dict('records'),
        "paper_target": {
            "r2": 0.729,
            "rmse": 47.6,
            "n_samples": 3139
        }
    }
    
    metrics_path = OUT / "baseline_3139_metrics.json"
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"  ✓ 评估指标已保存: {metrics_path}")
    
    return model, X_train, X_test, y_train, y_test, y_pred_test, feature_importance


def compute_shap_values(model, X_train, X_test):
    """计算SHAP值"""
    try:
        import shap
        print(f"\n[6/6] 计算SHAP值...")
        
        # 创建explainer
        explainer = shap.TreeExplainer(model)
        
        # 计算测试集的SHAP值
        shap_values = explainer.shap_values(X_test)
        
        # 转为DataFrame
        shap_df = pd.DataFrame(shap_values, columns=FEATURES, index=X_test.index)
        
        # 计算平均绝对SHAP值
        mean_abs_shap = shap_df.abs().mean().sort_values(ascending=False)
        
        print(f"\n  SHAP平均绝对重要性:")
        for feat, val in mean_abs_shap.items():
            print(f"    {feat:12s}: {val:.4f}")
        
        # 保存SHAP值
        shap_path = OUT / "baseline_3139_shap_values.csv"
        shap_df.to_csv(shap_path, index=False)
        print(f"\n  ✓ SHAP值已保存: {shap_path}")
        
        # 保存平均绝对SHAP
        shap_importance = pd.DataFrame({
            'feature': mean_abs_shap.index,
            'mean_abs_shap': mean_abs_shap.values
        })
        shap_importance_path = OUT / "baseline_3139_shap_importance.csv"
        shap_importance.to_csv(shap_importance_path, index=False)
        print(f"  ✓ SHAP重要性已保存: {shap_importance_path}")
        
        return shap_values, shap_df, mean_abs_shap
        
    except ImportError:
        print(f"\n⚠️  警告: 未安装shap包，跳过SHAP分析")
        print(f"   安装命令: pip install shap")
        return None, None, None


def main():
    print("=" * 70)
    print("训练Baseline 3139随机森林模型")
    print("=" * 70)
    
    # 加载数据
    df = load_data()
    
    # 训练模型
    model, X_train, X_test, y_train, y_test, y_pred_test, feature_importance = train_model(df)
    
    # 计算SHAP值
    shap_values, shap_df, mean_abs_shap = compute_shap_values(model, X_train, X_test)
    
    print("\n" + "=" * 70)
    print("✓ 训练完成！")
    print("=" * 70)
    print(f"\n输出文件位于: {OUT}")
    print(f"  - baseline_3139_rf_model.joblib")
    print(f"  - baseline_3139_predictions.csv")
    print(f"  - baseline_3139_feature_importance.csv")
    print(f"  - baseline_3139_metrics.json")
    if shap_values is not None:
        print(f"  - baseline_3139_shap_values.csv")
        print(f"  - baseline_3139_shap_importance.csv")


if __name__ == "__main__":
    main()
