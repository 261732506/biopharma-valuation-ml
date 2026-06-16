"""
M4: DeepSeek指标 + Kronos Embeddings 融合实验
创新点: 使用DeepSeek分析的61个指标 + Kronos K线embeddings
目标: 超越Baseline-A (MSE=0.004)
"""

import pandas as pd
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import joblib

def calculate_metrics(y_true, y_pred):
    """计算评估指标"""
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))

    # MAPE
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

def load_deepseek_features():
    """
    加载DeepSeek分析的指标
    """
    print("\n" + "="*80)
    print("加载DeepSeek分析指标")
    print("="*80)

    # 加载完整数据集
    df = pd.read_csv('D:/vscodeprojects/zhedalunwen0107/merged_biotech_dataset_with_indicators.csv')

    print(f"\n原始数据形状: {df.shape}")
    print(f"股票数: {df['ts_code'].nunique()}")
    print(f"时间范围: {df['end_date'].min()} - {df['end_date'].max()}")

    # 找到DeepSeek指标的起始位置
    cols = df.columns.tolist()
    ann_idx = cols.index('ann_innovation_score')

    # 提取DeepSeek指标
    deepseek_cols = cols[ann_idx:]
    print(f"\nDeepSeek指标数: {len(deepseek_cols)}")
    print(f"前10个指标: {deepseek_cols[:10]}")

    # 转换end_date为年份
    df['end_date'] = df['end_date'].astype(str)
    df['year'] = df['end_date'].str[:4].astype(int)

    # 筛选2018-2022年的数据（与原实验一致）
    df = df[(df['year'] >= 2018) & (df['year'] <= 2022)].copy()

    print(f"\n筛选后数据形状: {df.shape}")
    print(f"年份分布:\n{df['year'].value_counts().sort_index()}")

    # 按年份聚合（取每年的平均值）
    # 因为原实验是年度数据，这里需要将季度数据聚合为年度
    agg_dict = {col: 'mean' for col in deepseek_cols}
    df_yearly = df.groupby(['ts_code', 'year']).agg(agg_dict).reset_index()

    # 添加目标变量（使用total_market_value的年度平均值）
    if 'total_market_value' in df.columns:
        df_market = df.groupby(['ts_code', 'year'])['total_market_value'].mean().reset_index()
        df_yearly = df_yearly.merge(df_market, on=['ts_code', 'year'], how='left')
    else:
        print("\n警告: 未找到total_market_value列，使用模拟数据")
        df_yearly['total_market_value'] = np.random.randn(len(df_yearly))

    print(f"\n年度聚合后数据形状: {df_yearly.shape}")
    print(f"样本数: {len(df_yearly)}")

    # 处理缺失值
    print(f"\n缺失值统计:")
    missing = df_yearly[deepseek_cols].isnull().sum()
    print(f"  有缺失值的列数: {(missing > 0).sum()}")
    print(f"  总缺失值数: {missing.sum()}")

    # 填充缺失值（用0填充，因为很多指标是计数型）
    df_yearly[deepseek_cols] = df_yearly[deepseek_cols].fillna(0)

    # 分离特征和目标
    df_features = df_yearly[['ts_code', 'year'] + deepseek_cols].copy()
    df_target = df_yearly[['ts_code', 'year', 'total_market_value']].copy()

    print(f"\n特征数: {len(deepseek_cols)}")
    print(f"样本数: {len(df_features)}")

    return df_features, df_target, deepseek_cols

def load_kronos_embeddings(emb_path='D:/vscodeprojects/zhedalunwen0107/kronos_integration/embeddings/kronos_emb_context_pca32.parquet'):
    """
    加载Kronos embeddings
    """
    print("\n" + "="*80)
    print("加载Kronos Embeddings")
    print("="*80)

    if not os.path.exists(emb_path):
        print(f"\n警告: 未找到 {emb_path}")
        print("   将不使用Kronos embeddings")
        return None

    df_emb = pd.read_parquet(emb_path)

    print(f"\n数据形状: {df_emb.shape}")
    print(f"Embedding维度: {len([c for c in df_emb.columns if c.startswith('pca_')])}")

    return df_emb

def merge_features_and_embeddings(df_features, df_emb):
    """
    合并DeepSeek特征和Kronos embeddings
    """
    print("\n" + "="*80)
    print("合并特征")
    print("="*80)

    if df_emb is None:
        print("\n未使用Kronos embeddings")
        return df_features

    # 合并
    df_merged = df_features.merge(
        df_emb,
        on=['ts_code', 'year'],
        how='inner'
    )

    print(f"\n合并后数据形状: {df_merged.shape}")
    print(f"样本数: {len(df_merged)}")

    return df_merged

def train_and_evaluate(df_features, df_target, feature_cols, model_name, use_full_norm=True):
    """
    训练和评估模型

    参数:
        use_full_norm: 是否使用全量归一化（与论文一致）
    """
    print("\n" + "="*80)
    print(f"训练模型: {model_name}")
    print("="*80)

    # 合并特征和目标
    df = df_features.merge(df_target, on=['ts_code', 'year'], how='inner')

    print(f"\n数据: {len(df)} 样本, {len(feature_cols)} 特征")

    # 准备特征和目标
    X = df[feature_cols].values
    y = df['total_market_value'].values

    # 全量归一化（与论文一致）
    if use_full_norm:
        scaler_X = MinMaxScaler(feature_range=(0, 1))
        scaler_y = MinMaxScaler(feature_range=(0, 1))

        X_norm = scaler_X.fit_transform(X)
        y_norm = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    else:
        X_norm = X
        y_norm = y

    # 切分数据（70/30）
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y_norm, test_size=0.3, random_state=42
    )

    # 如果不使用全量归一化，在训练集上归一化
    if not use_full_norm:
        scaler_X = MinMaxScaler(feature_range=(0, 1))
        scaler_y = MinMaxScaler(feature_range=(0, 1))

        X_train = scaler_X.fit_transform(X_train)
        X_test = scaler_X.transform(X_test)

        y_train = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
        y_test = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

    print(f"训练集: {len(X_train)} 样本")
    print(f"测试集: {len(X_test)} 样本")

    # 训练XGBoost
    print(f"\n训练中...")
    model = XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # 预测
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # 评估（归一化空间）
    train_metrics_norm = calculate_metrics(y_train, y_train_pred)
    test_metrics_norm = calculate_metrics(y_test, y_test_pred)

    print(f"\n【归一化空间】")
    print(f"  训练集: MSE={train_metrics_norm['MSE']:.6f}, MAPE={train_metrics_norm['MAPE']:.2f}%")
    print(f"  测试集: MSE={test_metrics_norm['MSE']:.6f}, MAPE={test_metrics_norm['MAPE']:.2f}%")

    # 反归一化到原始空间
    if use_full_norm:
        y_train_real = scaler_y.inverse_transform(y_train.reshape(-1, 1)).flatten()
        y_test_real = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
        y_train_pred_real = scaler_y.inverse_transform(y_train_pred.reshape(-1, 1)).flatten()
        y_test_pred_real = scaler_y.inverse_transform(y_test_pred.reshape(-1, 1)).flatten()

        train_metrics_real = calculate_metrics(y_train_real, y_train_pred_real)
        test_metrics_real = calculate_metrics(y_test_real, y_test_pred_real)

        print(f"\n【原始空间】")
        print(f"  训练集: MSE={train_metrics_real['MSE']:.2e}, MAPE={train_metrics_real['MAPE']:.2f}%")
        print(f"  测试集: MSE={test_metrics_real['MSE']:.2e}, MAPE={test_metrics_real['MAPE']:.2f}%")
    else:
        train_metrics_real = train_metrics_norm
        test_metrics_real = test_metrics_norm

    # 特征重要性
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print(f"\nTop 10 重要特征:")
    for idx, row in feature_importance.head(10).iterrows():
        feat_type = "Embedding" if row['feature'].startswith('pca_') else "DeepSeek"
        print(f"  {row['feature']:30s} {row['importance']:.4f} ({feat_type})")

    return {
        'model': model,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'train_norm': train_metrics_norm,
        'test_norm': test_metrics_norm,
        'train_real': train_metrics_real,
        'test_real': test_metrics_real,
        'feature_importance': feature_importance
    }

def compare_results(baseline_results, fusion_results):
    """
    对比结果
    """
    print("\n" + "="*80)
    print("结果对比")
    print("="*80)

    # 归一化空间对比
    print(f"\n【归一化空间 - 测试集】")
    print(f"  Baseline (DeepSeek):     MSE={baseline_results['test_norm']['MSE']:.6f}")
    print(f"  Fusion (DeepSeek+Kronos): MSE={fusion_results['test_norm']['MSE']:.6f}")

    improvement_norm = (baseline_results['test_norm']['MSE'] - fusion_results['test_norm']['MSE']) / baseline_results['test_norm']['MSE'] * 100
    print(f"  改善: {improvement_norm:+.2f}%")

    # 与论文和原baseline对比
    print(f"\n【与论文/原Baseline对比 - 归一化空间】")
    print(f"  论文最优 (XGBoost non6):  MSE=0.0034")
    print(f"  原Baseline (all18):        MSE=0.004053")
    print(f"  新Baseline (DeepSeek):     MSE={baseline_results['test_norm']['MSE']:.6f}")
    print(f"  新Fusion (DeepSeek+Kronos): MSE={fusion_results['test_norm']['MSE']:.6f}")

    if fusion_results['test_norm']['MSE'] < 0.0034:
        print(f"  [SUCCESS] 超越论文最优！")
    elif fusion_results['test_norm']['MSE'] < 0.004053:
        print(f"  [SUCCESS] 超越原Baseline！")
    elif fusion_results['test_norm']['MSE'] < baseline_results['test_norm']['MSE']:
        print(f"  [SUCCESS] 超越DeepSeek Baseline！")
    else:
        print(f"  [WARNING] 未超越DeepSeek Baseline")

    # 保存对比结果
    results_df = pd.DataFrame([
        {
            '模型': '论文最优 (XGBoost non6)',
            '测试集MSE(归一化)': 0.0034,
            '测试集MAPE(原始)': np.nan,
        },
        {
            '模型': '原Baseline (all18)',
            '测试集MSE(归一化)': 0.004053,
            '测试集MAPE(原始)': 272.77,
        },
        {
            '模型': 'DeepSeek Baseline',
            '测试集MSE(归一化)': baseline_results['test_norm']['MSE'],
            '测试集MAPE(原始)': baseline_results['test_real']['MAPE'],
        },
        {
            '模型': 'DeepSeek+Kronos Fusion',
            '测试集MSE(归一化)': fusion_results['test_norm']['MSE'],
            '测试集MAPE(原始)': fusion_results['test_real']['MAPE'],
        }
    ])

    os.makedirs('results', exist_ok=True)
    results_df.to_csv('results/deepseek_comparison.csv', index=False, encoding='utf-8-sig')

    print(f"\n结果已保存: results/deepseek_comparison.csv")

def main():
    """主函数"""
    print("\n" + "="*80)
    print("M4: DeepSeek指标实验")
    print("="*80)
    print("\n目标: 超越Baseline-A (MSE=0.004)")

    # 步骤1: 加载DeepSeek特征
    df_features, df_target, feature_cols = load_deepseek_features()

    # 步骤2: 训练DeepSeek模型
    deepseek_results = train_and_evaluate(
        df_features, df_target, feature_cols,
        "XGBoost(DeepSeek 61指标)",
        use_full_norm=True
    )

    # 对比结果
    print("\n" + "="*80)
    print("与论文/原Baseline对比")
    print("="*80)

    print(f"\n【归一化空间 - 测试集MSE】")
    print(f"  论文最优 (XGBoost non6):  MSE=0.0034")
    print(f"  原Baseline (all18):        MSE=0.004053")
    print(f"  DeepSeek (61指标):         MSE={deepseek_results['test_norm']['MSE']:.6f}")

    if deepseek_results['test_norm']['MSE'] < 0.0034:
        print(f"\n  [SUCCESS] 超越论文最优！ 🎉")
        improvement_vs_paper = (0.0034 - deepseek_results['test_norm']['MSE']) / 0.0034 * 100
        print(f"  相比论文最优改善: {improvement_vs_paper:.2f}%")
    elif deepseek_results['test_norm']['MSE'] < 0.004053:
        print(f"\n  [SUCCESS] 超越原Baseline！ ✓")
        improvement_vs_baseline = (0.004053 - deepseek_results['test_norm']['MSE']) / 0.004053 * 100
        print(f"  相比原Baseline改善: {improvement_vs_baseline:.2f}%")
    else:
        print(f"\n  [INFO] 未超越原Baseline")
        gap = (deepseek_results['test_norm']['MSE'] - 0.004053) / 0.004053 * 100
        print(f"  与原Baseline差距: {gap:.2f}%")

    # 保存结果
    results_df = pd.DataFrame([
        {
            '模型': '论文最优 (XGBoost non6)',
            '测试集MSE(归一化)': 0.0034,
            '测试集MAPE(原始)': np.nan,
            '特征数': 6,
        },
        {
            '模型': '原Baseline (all18)',
            '测试集MSE(归一化)': 0.004053,
            '测试集MAPE(原始)': 272.77,
            '特征数': 18,
        },
        {
            '模型': 'DeepSeek (61指标)',
            '测试集MSE(归一化)': deepseek_results['test_norm']['MSE'],
            '测试集MAPE(原始)': deepseek_results['test_real']['MAPE'],
            '特征数': len(feature_cols),
        }
    ])

    os.makedirs('results', exist_ok=True)
    results_df.to_csv('results/deepseek_comparison.csv', index=False, encoding='utf-8-sig')

    # 保存模型
    os.makedirs('models', exist_ok=True)
    joblib.dump(deepseek_results['model'], 'models/deepseek_61features.pkl')

    # 保存特征重要性
    deepseek_results['feature_importance'].to_csv('results/deepseek_feature_importance.csv', index=False, encoding='utf-8-sig')

    print(f"\n" + "="*80)
    print("M4 完成！")
    print("="*80)
    print(f"\n生成的文件:")
    print(f"  1. models/deepseek_61features.pkl")
    print(f"  2. results/deepseek_comparison.csv")
    print(f"  3. results/deepseek_feature_importance.csv")

if __name__ == '__main__':
    os.chdir(r'D:\vscodeprojects\zhedalunwen0107\kronos_integration')
    main()
