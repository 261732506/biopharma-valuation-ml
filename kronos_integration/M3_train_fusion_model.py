"""
M3: 训练融合模型
目标: XGBoost(all18 + Kronos embeddings)
对比: Baseline-A (XGBoost all18, MSE=0.004)
"""

import pandas as pd
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import joblib

def calculate_metrics(y_true, y_pred):
    """计算评估指标"""
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))

    # MAPE - 过滤接近零的值
    mask = np.abs(y_true) > 1e-10
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan

    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
    }

def load_baseline_features():
    """
    加载基线特征 (all18)
    """
    print("\n" + "="*80)
    print("加载基线特征 (all18)")
    print("="*80)

    # 直接使用绝对路径
    X_path = 'D:/vscodeprojects/zhedalunwen0107/data/features/X_all18.csv'
    df = pd.read_csv(X_path)

    print(f"\n数据形状: {df.shape}")
    print(f"列: {df.columns.tolist()}")

    # 分离特征和目标
    exclude_cols = ['ts_code', 'year', 'trade_date', 'period', 'market_value']
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    df_features = df[['ts_code', 'year'] + feature_cols].copy()
    df_target = df[['ts_code', 'year', 'market_value']].copy()

    print(f"\n特征数: {len(feature_cols)}")
    print(f"样本数: {len(df_features)}")

    return df_features, df_target, feature_cols

def load_kronos_embeddings(emb_path='D:/vscodeprojects/zhedalunwen0107/kronos_integration/embeddings/kronos_emb_context_pca32.parquet'):
    """
    加载Kronos embeddings
    """
    print("\n" + "="*80)
    print("加载Kronos Embeddings")
    print("="*80)

    if not os.path.exists(emb_path):
        print(f"\n❌ 错误: 未找到 {emb_path}")
        print("   请先运行 M2_generate_embeddings.py")
        return None

    df_emb = pd.read_parquet(emb_path)

    print(f"\n数据形状: {df_emb.shape}")
    print(f"Embedding维度: {len([c for c in df_emb.columns if c.startswith('pca_')])}")

    return df_emb

def merge_features_and_embeddings(df_features, df_emb):
    """
    合并基线特征和Kronos embeddings
    """
    print("\n" + "="*80)
    print("合并特征")
    print("="*80)

    # 合并
    df_merged = df_features.merge(
        df_emb,
        on=['ts_code', 'year'],
        how='inner'
    )

    print(f"\n合并后形状: {df_merged.shape}")
    print(f"样本数: {len(df_merged)}")

    # 检查是否有缺失
    missing = len(df_features) - len(df_merged)
    if missing > 0:
        print(f"⚠️  {missing} 个样本缺少embedding")

    return df_merged

def train_baseline_model(df_features, df_target, feature_cols):
    """
    训练基线模型 (XGBoost all18)
    使用全量归一化策略（对齐实验2）
    """
    print("\n" + "="*80)
    print("训练基线模型: XGBoost(all18)")
    print("="*80)

    # 合并特征和目标
    df = df_features.merge(df_target, on=['ts_code', 'year'])

    X = df[feature_cols].values
    y = df['market_value'].values

    print(f"\n数据: {len(X)} 样本, {X.shape[1]} 特征")

    # 关键：全量归一化（对齐实验2）
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))

    X_norm = scaler_X.fit_transform(X)
    y_norm = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

    # 划分训练测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y_norm, test_size=0.3, random_state=42
    )

    print(f"训练集: {len(X_train)} 样本")
    print(f"测试集: {len(X_test)} 样本")

    # 训练XGBoost
    model = XGBRegressor(
        objective='reg:squarederror',
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1
    )

    print("\n训练中...")
    model.fit(X_train, y_train, verbose=False)

    # 预测
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # 计算指标（归一化空间）
    train_metrics_norm = calculate_metrics(y_train, y_train_pred)
    test_metrics_norm = calculate_metrics(y_test, y_test_pred)

    # 逆归一化到原始空间
    y_train_real = scaler_y.inverse_transform(y_train.reshape(-1, 1)).flatten()
    y_test_real = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_train_pred_real = scaler_y.inverse_transform(y_train_pred.reshape(-1, 1)).flatten()
    y_test_pred_real = scaler_y.inverse_transform(y_test_pred.reshape(-1, 1)).flatten()

    train_metrics_real = calculate_metrics(y_train_real, y_train_pred_real)
    test_metrics_real = calculate_metrics(y_test_real, y_test_pred_real)

    # 打印结果
    print(f"\n【归一化空间】")
    print(f"  训练集: MSE={train_metrics_norm['MSE']:.6f}, MAPE={train_metrics_norm['MAPE']:.2f}%")
    print(f"  测试集: MSE={test_metrics_norm['MSE']:.6f}, MAPE={test_metrics_norm['MAPE']:.2f}%")

    print(f"\n【原始空间】")
    print(f"  训练集: MSE={train_metrics_real['MSE']:.2e}, MAPE={train_metrics_real['MAPE']:.2f}%")
    print(f"  测试集: MSE={test_metrics_real['MSE']:.2e}, MAPE={test_metrics_real['MAPE']:.2f}%")

    return {
        'model': model,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'train_norm': train_metrics_norm,
        'test_norm': test_metrics_norm,
        'train_real': train_metrics_real,
        'test_real': test_metrics_real,
    }

def train_fusion_model(df_merged, df_target, feature_cols, emb_cols):
    """
    训练融合模型 (XGBoost all18 + embeddings)
    使用全量归一化策略
    """
    print("\n" + "="*80)
    print("训练融合模型: XGBoost(all18 + Kronos embeddings)")
    print("="*80)

    # 合并目标变量
    df = df_merged.merge(df_target, on=['ts_code', 'year'])

    # 所有特征
    all_feature_cols = feature_cols + emb_cols

    X = df[all_feature_cols].values
    y = df['market_value'].values

    print(f"\n数据: {len(X)} 样本, {X.shape[1]} 特征")
    print(f"  基线特征: {len(feature_cols)}")
    print(f"  Embedding: {len(emb_cols)}")

    # 全量归一化
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))

    X_norm = scaler_X.fit_transform(X)
    y_norm = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

    # 划分训练测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y_norm, test_size=0.3, random_state=42
    )

    print(f"训练集: {len(X_train)} 样本")
    print(f"测试集: {len(X_test)} 样本")

    # 训练XGBoost
    model = XGBRegressor(
        objective='reg:squarederror',
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1
    )

    print("\n训练中...")
    model.fit(X_train, y_train, verbose=False)

    # 预测
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # 计算指标（归一化空间）
    train_metrics_norm = calculate_metrics(y_train, y_train_pred)
    test_metrics_norm = calculate_metrics(y_test, y_test_pred)

    # 逆归一化到原始空间
    y_train_real = scaler_y.inverse_transform(y_train.reshape(-1, 1)).flatten()
    y_test_real = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_train_pred_real = scaler_y.inverse_transform(y_train_pred.reshape(-1, 1)).flatten()
    y_test_pred_real = scaler_y.inverse_transform(y_test_pred.reshape(-1, 1)).flatten()

    train_metrics_real = calculate_metrics(y_train_real, y_train_pred_real)
    test_metrics_real = calculate_metrics(y_test_real, y_test_pred_real)

    # 打印结果
    print(f"\n【归一化空间】")
    print(f"  训练集: MSE={train_metrics_norm['MSE']:.6f}, MAPE={train_metrics_norm['MAPE']:.2f}%")
    print(f"  测试集: MSE={test_metrics_norm['MSE']:.6f}, MAPE={test_metrics_norm['MAPE']:.2f}%")

    print(f"\n【原始空间】")
    print(f"  训练集: MSE={train_metrics_real['MSE']:.2e}, MAPE={train_metrics_real['MAPE']:.2f}%")
    print(f"  测试集: MSE={test_metrics_real['MSE']:.2e}, MAPE={test_metrics_real['MAPE']:.2f}%")

    # 特征重要性分析
    feature_importance = model.feature_importances_
    top_features_idx = np.argsort(feature_importance)[-10:][::-1]

    print(f"\nTop 10 重要特征:")
    for idx in top_features_idx:
        feat_name = all_feature_cols[idx]
        importance = feature_importance[idx]
        feat_type = "Embedding" if feat_name.startswith('pca_') else "Baseline"
        print(f"  {feat_name:30s} {importance:.4f} ({feat_type})")

    return {
        'model': model,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'train_norm': train_metrics_norm,
        'test_norm': test_metrics_norm,
        'train_real': train_metrics_real,
        'test_real': test_metrics_real,
        'feature_importance': feature_importance,
        'feature_names': all_feature_cols,
    }

def compare_results(baseline_results, fusion_results):
    """
    对比基线和融合模型的结果
    """
    print("\n" + "="*80)
    print("结果对比")
    print("="*80)

    # 归一化空间对比
    print("\n【归一化空间 - 测试集】")
    print(f"  Baseline (all18):        MSE={baseline_results['test_norm']['MSE']:.6f}")
    print(f"  Fusion (all18+Kronos):   MSE={fusion_results['test_norm']['MSE']:.6f}")

    improvement_norm = (baseline_results['test_norm']['MSE'] - fusion_results['test_norm']['MSE']) / baseline_results['test_norm']['MSE'] * 100
    print(f"  改善: {improvement_norm:+.2f}%")

    # 原始空间对比
    print("\n【原始空间 - 测试集】")
    print(f"  Baseline (all18):        MSE={baseline_results['test_real']['MSE']:.2e}, MAPE={baseline_results['test_real']['MAPE']:.2f}%")
    print(f"  Fusion (all18+Kronos):   MSE={fusion_results['test_real']['MSE']:.2e}, MAPE={fusion_results['test_real']['MAPE']:.2f}%")

    improvement_real = (baseline_results['test_real']['MSE'] - fusion_results['test_real']['MSE']) / baseline_results['test_real']['MSE'] * 100
    print(f"  改善: {improvement_norm:+.2f}%")

    # 与论文对比
    print("\n【与论文对比 - 归一化空间】")
    print(f"  论文最优 (XGBoost non6):  MSE=0.0034")
    print(f"  Baseline (all18):          MSE={baseline_results['test_norm']['MSE']:.6f}")
    print(f"  Fusion (all18+Kronos):     MSE={fusion_results['test_norm']['MSE']:.6f}")

    if fusion_results['test_norm']['MSE'] < 0.0034:
        print(f"  [SUCCESS] 超越论文最优！")
    elif fusion_results['test_norm']['MSE'] < baseline_results['test_norm']['MSE']:
        print(f"  [SUCCESS] 超越Baseline！")
    else:
        print(f"  [WARNING] 未超越Baseline")

    # 保存对比结果
    results_df = pd.DataFrame([
        {
            '模型': 'Baseline (all18)',
            '测试集MSE(归一化)': baseline_results['test_norm']['MSE'],
            '测试集MAPE(原始)': baseline_results['test_real']['MAPE'],
        },
        {
            '模型': 'Fusion (all18+Kronos)',
            '测试集MSE(归一化)': fusion_results['test_norm']['MSE'],
            '测试集MAPE(原始)': fusion_results['test_real']['MAPE'],
        }
    ])

    os.makedirs('results', exist_ok=True)
    results_df.to_csv('results/comparison.csv', index=False, encoding='utf-8-sig')

    print(f"\n结果已保存: results/comparison.csv")

def main():
    """主函数"""
    print("\n" + "="*80)
    print("M3: 训练融合模型")
    print("="*80)
    print("\n目标: 超越Baseline-A (MSE=0.004)")

    # 步骤1: 加载基线特征
    df_features, df_target, feature_cols = load_baseline_features()

    # 步骤2: 加载Kronos embeddings
    df_emb = load_kronos_embeddings()

    if df_emb is None:
        print("\n❌ 无法加载embeddings，退出")
        return

    emb_cols = [c for c in df_emb.columns if c.startswith('pca_')]

    # 步骤3: 合并特征
    df_merged = merge_features_and_embeddings(df_features, df_emb)

    # 步骤4: 训练基线模型
    baseline_results = train_baseline_model(df_features, df_target, feature_cols)

    # 步骤5: 训练融合模型
    fusion_results = train_fusion_model(df_merged, df_target, feature_cols, emb_cols)

    # 步骤6: 对比结果
    compare_results(baseline_results, fusion_results)

    # 保存模型
    os.makedirs('models', exist_ok=True)

    joblib.dump(baseline_results, 'models/baseline_all18.pkl')
    joblib.dump(fusion_results, 'models/fusion_all18_kronos.pkl')

    print("\n" + "="*80)
    print("M3 完成！")
    print("="*80)
    print("\n模型已保存:")
    print("  1. models/baseline_all18.pkl")
    print("  2. models/fusion_all18_kronos.pkl")
    print("  3. results/comparison.csv")

if __name__ == '__main__':
    main()
