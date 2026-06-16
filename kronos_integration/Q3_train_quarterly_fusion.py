"""
Q3: 季度级融合模型训练
结合季度财务指标 + Kronos K线embeddings
目标: 超越论文年度baseline (MSE=0.004)
"""

import pandas as pd
import numpy as np
import os
import sys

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

def load_quarterly_financial_features():
    """
    从merged_biotech_dataset_with_indicators.csv加载季度财务数据
    提取与论文相同的18个指标
    """
    print("\n" + "="*80)
    print("加载季度财务特征")
    print("="*80)

    # 加载完整数据集
    df = pd.read_csv('D:/vscodeprojects/zhedalunwen0107/merged_biotech_dataset_with_indicators.csv')

    print(f"\n原始数据形状: {df.shape}")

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

    print(f"\n筛选后数据形状: {df.shape}")
    print(f"年份分布:\n{df['year'].value_counts().sort_index()}")

    # 选择与论文相同的18个指标（财务+非财务）
    # 财务指标（12个）
    financial_cols = [
        'roe', 'roa', 'eps', 'gross_margin', 'netprofit_margin',
        'revenue_growth', 'assets_growth', 'receivable_turnover',
        'quick_ratio', 'debt_to_assets', 'rd_expense', 'rd_to_revenue'
    ]

    # 非财务指标（6个）
    non_financial_cols = [
        'pe_ratio', 'pb_ratio', 'ps_ratio',
        'avg_turnover_rate', 'price_volatility', 'dividend_yield'
    ]

    all_cols = financial_cols + non_financial_cols

    # 检查列是否存在
    missing_cols = [c for c in all_cols if c not in df.columns]
    if missing_cols:
        print(f"\n警告: 缺失列: {missing_cols}")
        all_cols = [c for c in all_cols if c in df.columns]

    print(f"\n使用的特征数: {len(all_cols)}")
    print(f"特征列表: {all_cols}")

    # 提取特征和目标
    df_features = df[['ts_code', 'year', 'quarter'] + all_cols].copy()

    # 目标变量：total_market_value
    if 'total_market_value' in df.columns:
        df_target = df[['ts_code', 'year', 'quarter', 'total_market_value']].copy()
    else:
        print("\n警告: 未找到total_market_value，使用模拟数据")
        df_target = df[['ts_code', 'year', 'quarter']].copy()
        df_target['total_market_value'] = np.random.randn(len(df_target))

    # 处理缺失值
    print(f"\n缺失值统计:")
    missing = df_features[all_cols].isnull().sum()
    print(f"  有缺失值的列数: {(missing > 0).sum()}")
    print(f"  总缺失值数: {missing.sum()}")

    # 用中位数填充缺失值
    for col in all_cols:
        if df_features[col].isnull().sum() > 0:
            median_val = df_features[col].median()
            df_features[col].fillna(median_val, inplace=True)

    print(f"\n特征数: {len(all_cols)}")
    print(f"样本数: {len(df_features)}")

    return df_features, df_target, all_cols

def load_kronos_embeddings():
    """加载季度级Kronos embeddings"""
    print("\n" + "="*80)
    print("加载Kronos Embeddings")
    print("="*80)

    emb_path = 'embeddings/quarterly_kronos_pca16.parquet'

    if not os.path.exists(emb_path):
        print(f"\n警告: 未找到 {emb_path}")
        return None

    df_emb = pd.read_parquet(emb_path)

    print(f"\n数据形状: {df_emb.shape}")
    print(f"Embedding维度: {len([c for c in df_emb.columns if c.startswith('kronos_')])}")

    return df_emb

def merge_features(df_features, df_emb):
    """合并财务特征和Kronos embeddings"""
    print("\n" + "="*80)
    print("合并特征")
    print("="*80)

    if df_emb is None:
        print("\n未使用Kronos embeddings")
        return df_features

    # 合并
    df_merged = df_features.merge(
        df_emb,
        on=['ts_code', 'year', 'quarter'],
        how='inner'
    )

    print(f"\n合并后数据形状: {df_merged.shape}")
    print(f"样本数: {len(df_merged)}")

    return df_merged

def train_and_evaluate(df_features, df_target, feature_cols, model_name, use_full_norm=True):
    """训练和评估模型"""
    print("\n" + "="*80)
    print(f"训练模型: {model_name}")
    print("="*80)

    # 合并特征和目标
    df = df_features.merge(df_target, on=['ts_code', 'year', 'quarter'], how='inner')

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
        feat_type = "Kronos" if row['feature'].startswith('kronos_') else "Financial"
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

def main():
    """主函数"""
    print("\n" + "="*80)
    print("Q3: 季度级融合模型实验")
    print("="*80)
    print("\n创新点:")
    print("  1. 时间粒度: 年度 → 季度 (样本量 475 → 1900)")
    print("  2. K线窗口: 512根 → 63根 (更匹配Kronos设计)")
    print("  3. 特征融合: 财务指标 + K线embeddings")
    print("\n目标: 超越论文年度baseline (MSE=0.004)")

    # 步骤1: 加载季度财务特征
    df_features, df_target, feature_cols = load_quarterly_financial_features()

    # 步骤2: 训练季度Baseline（仅财务指标）
    print("\n" + "="*80)
    print("实验1: 季度Baseline（仅财务指标）")
    print("="*80)

    quarterly_baseline_results = train_and_evaluate(
        df_features, df_target, feature_cols,
        "XGBoost(季度财务指标)",
        use_full_norm=True
    )

    # 步骤3: 加载Kronos embeddings
    df_emb = load_kronos_embeddings()

    # 步骤4: 训练融合模型
    if df_emb is not None:
        print("\n" + "="*80)
        print("实验2: 季度融合模型（财务 + Kronos）")
        print("="*80)

        df_merged = merge_features(df_features, df_emb)
        kronos_cols = [c for c in df_emb.columns if c.startswith('kronos_')]
        fusion_feature_cols = feature_cols + kronos_cols

        quarterly_fusion_results = train_and_evaluate(
            df_merged, df_target, fusion_feature_cols,
            "XGBoost(季度财务 + Kronos)",
            use_full_norm=True
        )

        # 步骤5: 对比结果
        print("\n" + "="*80)
        print("结果对比")
        print("="*80)

        print(f"\n【归一化空间 - 测试集MSE】")
        print(f"  论文年度Baseline (all18):     MSE=0.004053")
        print(f"  季度Baseline (财务指标):       MSE={quarterly_baseline_results['test_norm']['MSE']:.6f}")
        print(f"  季度Fusion (财务+Kronos):      MSE={quarterly_fusion_results['test_norm']['MSE']:.6f}")

        # 计算改善
        improvement_vs_paper = (0.004053 - quarterly_fusion_results['test_norm']['MSE']) / 0.004053 * 100
        improvement_vs_quarterly = (quarterly_baseline_results['test_norm']['MSE'] - quarterly_fusion_results['test_norm']['MSE']) / quarterly_baseline_results['test_norm']['MSE'] * 100

        print(f"\n【改善效果】")
        print(f"  相比论文年度Baseline: {improvement_vs_paper:+.2f}%")
        print(f"  相比季度Baseline:     {improvement_vs_quarterly:+.2f}%")

        if quarterly_fusion_results['test_norm']['MSE'] < 0.004053:
            print(f"\n  [SUCCESS] 超越论文年度Baseline！")
        elif quarterly_fusion_results['test_norm']['MSE'] < quarterly_baseline_results['test_norm']['MSE']:
            print(f"\n  [SUCCESS] Kronos embeddings有效！")
        else:
            print(f"\n  [INFO] Kronos embeddings未带来提升")

        # 保存结果
        results_df = pd.DataFrame([
            {
                '模型': '论文年度Baseline (all18)',
                '时间粒度': '年度',
                '样本数': 475,
                '测试集MSE(归一化)': 0.004053,
                '特征数': 18,
            },
            {
                '模型': '季度Baseline (财务指标)',
                '时间粒度': '季度',
                '样本数': len(df_features),
                '测试集MSE(归一化)': quarterly_baseline_results['test_norm']['MSE'],
                '特征数': len(feature_cols),
            },
            {
                '模型': '季度Fusion (财务+Kronos)',
                '时间粒度': '季度',
                '样本数': len(df_merged),
                '测试集MSE(归一化)': quarterly_fusion_results['test_norm']['MSE'],
                '特征数': len(fusion_feature_cols),
            }
        ])

        os.makedirs('results', exist_ok=True)
        results_df.to_csv('results/quarterly_comparison.csv', index=False, encoding='utf-8-sig')

        # 保存模型
        os.makedirs('models', exist_ok=True)
        joblib.dump(quarterly_baseline_results['model'], 'models/quarterly_baseline.pkl')
        joblib.dump(quarterly_fusion_results['model'], 'models/quarterly_fusion.pkl')

        # 保存特征重要性
        quarterly_fusion_results['feature_importance'].to_csv('results/quarterly_feature_importance.csv', index=False, encoding='utf-8-sig')

        print(f"\n" + "="*80)
        print("Q3 完成！")
        print("="*80)
        print(f"\n生成的文件:")
        print(f"  1. models/quarterly_baseline.pkl")
        print(f"  2. models/quarterly_fusion.pkl")
        print(f"  3. results/quarterly_comparison.csv")
        print(f"  4. results/quarterly_feature_importance.csv")

    else:
        print("\n未找到Kronos embeddings，仅训练季度baseline")

if __name__ == '__main__':
    os.chdir(r'D:\vscodeprojects\zhedalunwen0107\kronos_integration')
    main()
