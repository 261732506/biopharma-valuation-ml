"""
Q3_final: 季度级融合模型（最终版）
使用真实的季度财务数据 + Kronos K线embeddings
"""

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import joblib

def calculate_metrics(y_true, y_pred):
    """计算评估指标"""
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))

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

def load_annual_baseline():
    """加载原论文的年度数据作为baseline"""
    print("\n" + "="*80)
    print("Experiment 1: Annual Baseline (Paper Replication)")
    print("="*80)

    df = pd.read_csv('../data/features/X_all18.csv')

    print(f"\nData shape: {df.shape}")
    print(f"Samples: {len(df)}")
    print(f"Stocks: {df['ts_code'].nunique()}")
    print(f"Years: {sorted(df['year'].unique())}")

    # 18个特征
    feature_cols = [
        'ROA', 'ROE', 'EBITDA利润率', 'EPS',
        '总资产周转', '流动比率', '速动比率',
        '资产负债率', '营业收入增长率', '研发费用占比', '研发营收比'
    ]

    # 检查列是否存在
    available_cols = [c for c in feature_cols if c in df.columns]
    print(f"\nAvailable features: {len(available_cols)}")

    # 提取特征和目标
    X = df[available_cols].values
    y = df['market_value'].values

    # 处理缺失值
    X = np.nan_to_num(X, nan=0.0)

    # 全量归一化
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))

    X_norm = scaler_X.fit_transform(X)
    y_norm = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

    # 切分数据（70/30）
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y_norm, test_size=0.3, random_state=42
    )

    print(f"\nTrain: {len(X_train)} samples")
    print(f"Test: {len(X_test)} samples")

    # 训练XGBoost
    model = XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # 预测
    y_test_pred = model.predict(X_test)

    # 评估
    test_metrics = calculate_metrics(y_test, y_test_pred)

    print(f"\n[Normalized Space]")
    print(f"  Test MSE: {test_metrics['MSE']:.6f}")
    print(f"  Test MAPE: {test_metrics['MAPE']:.2f}%")

    return test_metrics['MSE'], available_cols

def load_quarterly_data():
    """加载真实的季度财务数据"""
    print("\n" + "="*80)
    print("Loading Real Quarterly Financial Data")
    print("="*80)

    # 加载完整数据集
    df = pd.read_csv('../merged_biotech_dataset_with_indicators.csv')

    print(f"\nOriginal data shape: {df.shape}")

    # 转换end_date为年份和季度
    df['end_date'] = df['end_date'].astype(str)
    df['year'] = df['end_date'].str[:4].astype(int)
    df['month'] = df['end_date'].str[4:6].astype(int)

    # 映射月份到季度
    df['quarter'] = df['month'].map({
        3: 1, 6: 2, 9: 3, 12: 4,
        1: 1, 2: 1, 4: 2, 5: 2, 7: 3, 8: 3, 10: 4, 11: 4
    })

    # 筛选2018-2022年
    df = df[(df['year'] >= 2018) & (df['year'] <= 2022)].copy()

    print(f"\nFiltered data shape: {df.shape}")
    print(f"Stocks: {df['ts_code'].nunique()}")
    print(f"Years: {sorted(df['year'].unique())}")

    # 选择与论文对应的财务指标
    financial_cols = [
        'roe', 'roa', 'eps', 'gross_margin', 'netprofit_margin',
        'revenue_growth', 'assets_growth', 'receivable_turnover',
        'quick_ratio', 'debt_to_assets', 'rd_expense', 'rd_to_revenue',
        'pe_ratio', 'pb_ratio', 'ps_ratio',
        'avg_turnover_rate', 'price_volatility', 'dividend_yield'
    ]

    # 检查列是否存在
    available_cols = [c for c in financial_cols if c in df.columns]
    print(f"\nAvailable financial features: {len(available_cols)}")

    # 提取特征和目标
    df_features = df[['ts_code', 'year', 'quarter'] + available_cols].copy()

    # 目标变量
    if 'total_market_value' in df.columns:
        df_features['market_value'] = df['total_market_value']
    else:
        print("\nWarning: total_market_value not found")
        return None, None

    # 处理缺失值
    for col in available_cols:
        if df_features[col].isnull().sum() > 0:
            median_val = df_features[col].median()
            df_features[col].fillna(median_val, inplace=True)

    print(f"\nQuarterly samples: {len(df_features)}")

    return df_features, available_cols

def train_quarterly_baseline(df_quarterly, feature_cols):
    """训练季度baseline（仅财务指标）"""
    print("\n" + "="*80)
    print("Experiment 2: Quarterly Baseline (Financial Only)")
    print("="*80)

    # 准备特征和目标
    X = df_quarterly[feature_cols].values
    y = df_quarterly['market_value'].values

    # 全量归一化
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))

    X_norm = scaler_X.fit_transform(X)
    y_norm = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

    # 切分数据（70/30）
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y_norm, test_size=0.3, random_state=42
    )

    print(f"\nTrain: {len(X_train)} samples")
    print(f"Test: {len(X_test)} samples")
    print(f"Features: {len(feature_cols)}")

    # 训练XGBoost
    model = XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # 预测
    y_test_pred = model.predict(X_test)

    # 评估
    test_metrics = calculate_metrics(y_test, y_test_pred)

    print(f"\n[Normalized Space]")
    print(f"  Test MSE: {test_metrics['MSE']:.6f}")
    print(f"  Test MAPE: {test_metrics['MAPE']:.2f}%")

    return test_metrics['MSE']

def load_kronos_embeddings():
    """加载季度级Kronos embeddings"""
    print("\n" + "="*80)
    print("Loading Kronos Embeddings")
    print("="*80)

    emb_path = 'embeddings/quarterly_kronos_pca16.parquet'

    if not os.path.exists(emb_path):
        print(f"\nWarning: {emb_path} not found")
        return None

    df_emb = pd.read_parquet(emb_path)

    print(f"\nData shape: {df_emb.shape}")
    print(f"Embedding dim: {len([c for c in df_emb.columns if c.startswith('kronos_')])}")

    return df_emb

def train_quarterly_fusion(df_quarterly, df_emb, feature_cols):
    """训练季度融合模型（财务 + Kronos）"""
    print("\n" + "="*80)
    print("Experiment 3: Quarterly Fusion (Financial + Kronos)")
    print("="*80)

    if df_emb is None:
        print("\nKronos embeddings not found")
        return None

    # 合并
    df_merged = df_quarterly.merge(
        df_emb,
        on=['ts_code', 'year', 'quarter'],
        how='inner'
    )

    print(f"\nMerged samples: {len(df_merged)}")

    # 准备特征
    kronos_cols = [c for c in df_emb.columns if c.startswith('kronos_')]
    fusion_feature_cols = feature_cols + kronos_cols

    X = df_merged[fusion_feature_cols].values
    y = df_merged['market_value'].values

    # 全量归一化
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))

    X_norm = scaler_X.fit_transform(X)
    y_norm = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

    # 切分数据（70/30）
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y_norm, test_size=0.3, random_state=42
    )

    print(f"\nTrain: {len(X_train)} samples")
    print(f"Test: {len(X_test)} samples")
    print(f"Features: {len(fusion_feature_cols)} (Financial:{len(feature_cols)} + Kronos:{len(kronos_cols)})")

    # 训练XGBoost
    model = XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # 预测
    y_test_pred = model.predict(X_test)

    # 评估
    test_metrics = calculate_metrics(y_test, y_test_pred)

    print(f"\n[Normalized Space]")
    print(f"  Test MSE: {test_metrics['MSE']:.6f}")
    print(f"  Test MAPE: {test_metrics['MAPE']:.2f}%")

    # 特征重要性
    feature_importance = pd.DataFrame({
        'feature': fusion_feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print(f"\nTop 10 Important Features:")
    for idx, row in feature_importance.head(10).iterrows():
        feat_type = "Kronos" if row['feature'].startswith('kronos_') else "Financial"
        print(f"  {row['feature']:30s} {row['importance']:.4f} ({feat_type})")

    # 统计Kronos特征的总重要性
    kronos_importance = feature_importance[feature_importance['feature'].str.startswith('kronos_')]['importance'].sum()
    financial_importance = feature_importance[~feature_importance['feature'].str.startswith('kronos_')]['importance'].sum()

    print(f"\nFeature Importance Summary:")
    print(f"  Financial: {financial_importance:.4f} ({financial_importance/(kronos_importance+financial_importance)*100:.1f}%)")
    print(f"  Kronos:    {kronos_importance:.4f} ({kronos_importance/(kronos_importance+financial_importance)*100:.1f}%)")

    return test_metrics['MSE'], feature_importance

def main():
    """主函数"""
    print("\n" + "="*80)
    print("Quarterly Fusion Model Experiment (Final Version)")
    print("="*80)
    print("\nInnovations:")
    print("  1. Time granularity: Annual -> Quarterly (475 -> 1900 samples)")
    print("  2. K-line window: None -> 63-day (capture market expectations)")
    print("  3. Feature fusion: Financial + K-line embeddings")
    print("\nGoal: Beat paper annual baseline (MSE=0.004053)")

    # 步骤1: 年度baseline
    annual_mse, annual_cols = load_annual_baseline()

    # 步骤2: 加载真实季度数据
    df_quarterly, quarterly_cols = load_quarterly_data()

    if df_quarterly is None:
        print("\nFailed to load quarterly data")
        return

    # 步骤3: 训练季度baseline
    quarterly_baseline_mse = train_quarterly_baseline(df_quarterly, quarterly_cols)

    # 步骤4: 加载Kronos embeddings
    df_emb = load_kronos_embeddings()

    # 步骤5: 训练季度融合模型
    if df_emb is not None:
        quarterly_fusion_mse, feature_importance = train_quarterly_fusion(df_quarterly, df_emb, quarterly_cols)

        if quarterly_fusion_mse is not None:
            # 步骤6: 对比结果
            print("\n" + "="*80)
            print("Results Comparison")
            print("="*80)

            print(f"\n[Normalized Space - Test MSE]")
            print(f"  Paper Annual Baseline (all18):  MSE=0.004053")
            print(f"  Our Annual Baseline (replicate): MSE={annual_mse:.6f}")
            print(f"  Quarterly Baseline (financial):  MSE={quarterly_baseline_mse:.6f}")
            print(f"  Quarterly Fusion (fin+Kronos):   MSE={quarterly_fusion_mse:.6f}")

            # 计算改善
            improvement_vs_paper = (0.004053 - quarterly_fusion_mse) / 0.004053 * 100
            improvement_vs_quarterly = (quarterly_baseline_mse - quarterly_fusion_mse) / quarterly_baseline_mse * 100

            print(f"\n[Improvement]")
            print(f"  vs Paper Annual Baseline: {improvement_vs_paper:+.2f}%")
            print(f"  vs Quarterly Baseline:    {improvement_vs_quarterly:+.2f}%")

            if quarterly_fusion_mse < 0.004053:
                print(f"\n  SUCCESS: Beat paper annual baseline!")
            if quarterly_fusion_mse < quarterly_baseline_mse:
                print(f"  SUCCESS: Kronos embeddings are effective!")
            else:
                print(f"  INFO: Kronos embeddings did not improve performance")

            # 保存结果
            os.makedirs('results', exist_ok=True)

            results_df = pd.DataFrame([
                {
                    'Model': 'Paper Annual Baseline (all18)',
                    'Time Granularity': 'Annual',
                    'Samples': 475,
                    'Test MSE (Normalized)': 0.004053,
                    'Features': 18,
                },
                {
                    'Model': 'Our Annual Baseline (replicate)',
                    'Time Granularity': 'Annual',
                    'Samples': 475,
                    'Test MSE (Normalized)': annual_mse,
                    'Features': len(annual_cols),
                },
                {
                    'Model': 'Quarterly Baseline (financial)',
                    'Time Granularity': 'Quarterly',
                    'Samples': len(df_quarterly),
                    'Test MSE (Normalized)': quarterly_baseline_mse,
                    'Features': len(quarterly_cols),
                },
                {
                    'Model': 'Quarterly Fusion (fin+Kronos)',
                    'Time Granularity': 'Quarterly',
                    'Samples': len(df_quarterly),
                    'Test MSE (Normalized)': quarterly_fusion_mse,
                    'Features': len(quarterly_cols) + 16,
                }
            ])

            results_df.to_csv('results/quarterly_comparison_final.csv', index=False, encoding='utf-8-sig')

            # 保存特征重要性
            feature_importance.to_csv('results/quarterly_feature_importance_final.csv', index=False, encoding='utf-8-sig')

            print(f"\n" + "="*80)
            print("Experiment Completed!")
            print("="*80)
            print(f"\nGenerated files:")
            print(f"  1. results/quarterly_comparison_final.csv")
            print(f"  2. results/quarterly_feature_importance_final.csv")

    else:
        print("\nKronos embeddings not found, cannot train fusion model")

if __name__ == '__main__':
    os.chdir(r'D:\vscodeprojects\zhedalunwen0107\kronos_integration')
    main()
