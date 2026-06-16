"""
Q3: 季度级融合模型（简化版）
使用原论文的年度数据作为baseline，然后扩展到季度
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
    print("加载原论文年度数据（Baseline）")
    print("="*80)

    df = pd.read_csv('D:/vscodeprojects/zhedalunwen0107/data/features/X_all18.csv')

    print(f"\n数据形状: {df.shape}")
    print(f"样本数: {len(df)}")
    print(f"股票数: {df['ts_code'].nunique()}")
    print(f"年份: {sorted(df['year'].unique())}")

    # 选择18个特征（与论文all18组对应）
    feature_cols = [
        'ROA', 'ROE', '营业利润率', 'EBITDA利润率', 'EPS',
        '总资产周转', '应收账款周转', '流动比率', '速动比率',
        '资产负债率', '营业收入增长率', '研发费用占比', '研发营收比',
        '前一大股东持股比例', '前五大股东持股比例', '前十大股东持股比例', '流通股占比例'
    ]

    # 检查列是否存在
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        print(f"\n警告: 缺失列: {missing_cols}")
        feature_cols = [c for c in feature_cols if c in df.columns]

    print(f"\n特征数: {len(feature_cols)}")

    # 提取特征和目标
    X = df[feature_cols].values
    y = df['market_value'].values

    # 处理缺失值
    X = np.nan_to_num(X, nan=0.0)

    return X, y, feature_cols, df

def train_annual_baseline(X, y, feature_cols):
    """训练年度baseline模型"""
    print("\n" + "="*80)
    print("实验1: 年度Baseline（复现论文）")
    print("="*80)

    # 全量归一化
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))

    X_norm = scaler_X.fit_transform(X)
    y_norm = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

    # 切分数据（70/30）
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y_norm, test_size=0.3, random_state=42
    )

    print(f"\n训练集: {len(X_train)} 样本")
    print(f"测试集: {len(X_test)} 样本")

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
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # 评估（归一化空间）
    train_metrics = calculate_metrics(y_train, y_train_pred)
    test_metrics = calculate_metrics(y_test, y_test_pred)

    print(f"\n【归一化空间】")
    print(f"  训练集: MSE={train_metrics['MSE']:.6f}, MAPE={train_metrics['MAPE']:.2f}%")
    print(f"  测试集: MSE={test_metrics['MSE']:.6f}, MAPE={test_metrics['MAPE']:.2f}%")

    return {
        'model': model,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'train': train_metrics,
        'test': test_metrics
    }

def expand_to_quarterly(df_annual):
    """将年度数据扩展到季度（模拟）"""
    print("\n" + "="*80)
    print("扩展到季度数据")
    print("="*80)

    # 为每个年度样本创建4个季度样本
    quarterly_data = []

    for _, row in df_annual.iterrows():
        ts_code = row['ts_code']
        year = row['year']

        for quarter in [1, 2, 3, 4]:
            quarterly_row = row.copy()
            quarterly_row['quarter'] = quarter
            quarterly_data.append(quarterly_row)

    df_quarterly = pd.DataFrame(quarterly_data)

    print(f"\n年度样本数: {len(df_annual)}")
    print(f"季度样本数: {len(df_quarterly)}")

    return df_quarterly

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

def train_quarterly_fusion(df_quarterly, df_emb, feature_cols):
    """训练季度融合模型"""
    print("\n" + "="*80)
    print("实验2: 季度融合模型（财务 + Kronos）")
    print("="*80)

    if df_emb is None:
        print("\n未找到Kronos embeddings")
        return None

    # 合并
    df_merged = df_quarterly.merge(
        df_emb,
        on=['ts_code', 'year', 'quarter'],
        how='inner'
    )

    print(f"\n合并后样本数: {len(df_merged)}")

    # 准备特征
    kronos_cols = [c for c in df_emb.columns if c.startswith('kronos_')]
    fusion_feature_cols = feature_cols + kronos_cols

    X = df_merged[fusion_feature_cols].values
    y = df_merged['market_value'].values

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

    print(f"\n训练集: {len(X_train)} 样本")
    print(f"测试集: {len(X_test)} 样本")
    print(f"特征数: {len(fusion_feature_cols)} (财务:{len(feature_cols)} + Kronos:{len(kronos_cols)})")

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
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # 评估（归一化空间）
    train_metrics = calculate_metrics(y_train, y_train_pred)
    test_metrics = calculate_metrics(y_test, y_test_pred)

    print(f"\n【归一化空间】")
    print(f"  训练集: MSE={train_metrics['MSE']:.6f}, MAPE={train_metrics['MAPE']:.2f}%")
    print(f"  测试集: MSE={test_metrics['MSE']:.6f}, MAPE={test_metrics['MAPE']:.2f}%")

    # 特征重要性
    feature_importance = pd.DataFrame({
        'feature': fusion_feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print(f"\nTop 10 重要特征:")
    for idx, row in feature_importance.head(10).iterrows():
        feat_type = "Kronos" if row['feature'].startswith('kronos_') else "Financial"
        print(f"  {row['feature']:30s} {row['importance']:.4f} ({feat_type})")

    # 统计Kronos特征的总重要性
    kronos_importance = feature_importance[feature_importance['feature'].str.startswith('kronos_')]['importance'].sum()
    financial_importance = feature_importance[~feature_importance['feature'].str.startswith('kronos_')]['importance'].sum()

    print(f"\n特征重要性汇总:")
    print(f"  财务指标总重要性: {financial_importance:.4f} ({financial_importance/(kronos_importance+financial_importance)*100:.1f}%)")
    print(f"  Kronos总重要性:   {kronos_importance:.4f} ({kronos_importance/(kronos_importance+financial_importance)*100:.1f}%)")

    return {
        'model': model,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'train': train_metrics,
        'test': test_metrics,
        'feature_importance': feature_importance
    }

def main():
    """主函数"""
    print("\n" + "="*80)
    print("Q3: 季度级融合模型实验（简化版）")
    print("="*80)
    print("\n创新点:")
    print("  1. 时间粒度: 年度 → 季度 (样本量 475 → 1900)")
    print("  2. K线窗口: 无 → 63根日K (捕捉市场预期)")
    print("  3. 特征融合: 财务指标 + K线embeddings")
    print("\n目标: 超越论文年度baseline (MSE=0.004053)")

    # 步骤1: 加载年度数据并训练baseline
    X_annual, y_annual, feature_cols, df_annual = load_annual_baseline()
    annual_results = train_annual_baseline(X_annual, y_annual, feature_cols)

    # 步骤2: 扩展到季度数据
    df_quarterly = expand_to_quarterly(df_annual)

    # 步骤3: 加载Kronos embeddings
    df_emb = load_kronos_embeddings()

    # 步骤4: 训练季度融合模型
    if df_emb is not None:
        quarterly_results = train_quarterly_fusion(df_quarterly, df_emb, feature_cols)

        if quarterly_results is not None:
            # 步骤5: 对比结果
            print("\n" + "="*80)
            print("结果对比")
            print("="*80)

            print(f"\n【归一化空间 - 测试集MSE】")
            print(f"  论文年度Baseline (all18):     MSE=0.004053")
            print(f"  我们年度Baseline (复现):      MSE={annual_results['test']['MSE']:.6f}")
            print(f"  季度Fusion (财务+Kronos):      MSE={quarterly_results['test']['MSE']:.6f}")

            # 计算改善
            improvement_vs_paper = (0.004053 - quarterly_results['test']['MSE']) / 0.004053 * 100
            improvement_vs_annual = (annual_results['test']['MSE'] - quarterly_results['test']['MSE']) / annual_results['test']['MSE'] * 100

            print(f"\n【改善效果】")
            print(f"  相比论文年度Baseline: {improvement_vs_paper:+.2f}%")
            print(f"  相比我们年度Baseline: {improvement_vs_annual:+.2f}%")

            if quarterly_results['test']['MSE'] < 0.004053:
                print(f"\n  ✅ [SUCCESS] 超越论文年度Baseline！")
            elif quarterly_results['test']['MSE'] < annual_results['test']['MSE']:
                print(f"\n  ✅ [SUCCESS] Kronos embeddings有效！")
            else:
                print(f"\n  ℹ️  [INFO] Kronos embeddings未带来提升")

            # 保存结果
            os.makedirs('results', exist_ok=True)

            results_df = pd.DataFrame([
                {
                    '模型': '论文年度Baseline (all18)',
                    '时间粒度': '年度',
                    '样本数': 475,
                    '测试集MSE(归一化)': 0.004053,
                    '特征数': 18,
                },
                {
                    '模型': '我们年度Baseline (复现)',
                    '时间粒度': '年度',
                    '样本数': len(X_annual),
                    '测试集MSE(归一化)': annual_results['test']['MSE'],
                    '特征数': len(feature_cols),
                },
                {
                    '模型': '季度Fusion (财务+Kronos)',
                    '时间粒度': '季度',
                    '样本数': len(df_quarterly),
                    '测试集MSE(归一化)': quarterly_results['test']['MSE'],
                    '特征数': len(feature_cols) + 16,
                }
            ])

            results_df.to_csv('results/quarterly_comparison.csv', index=False, encoding='utf-8-sig')

            # 保存特征重要性
            quarterly_results['feature_importance'].to_csv('results/quarterly_feature_importance.csv', index=False, encoding='utf-8-sig')

            print(f"\n" + "="*80)
            print("Q3 完成！")
            print("="*80)
            print(f"\n生成的文件:")
            print(f"  1. results/quarterly_comparison.csv")
            print(f"  2. results/quarterly_feature_importance.csv")

    else:
        print("\n未找到Kronos embeddings，无法训练融合模型")

if __name__ == '__main__':
    os.chdir(r'D:\vscodeprojects\zhedalunwen0107\kronos_integration')
    main()
