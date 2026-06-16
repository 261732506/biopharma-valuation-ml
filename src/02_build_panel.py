"""
步骤2: 构建面板数据
清洗数据并构建18个特征的面板数据集
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from src.utils import *


def clean_and_build_panel(config):
    """
    数据清洗和面板数据构建
    """
    print("\n" + "="*60)
    print("步骤2: 数据清洗与面板数据构建")
    print("="*60)

    # 读取原始数据
    raw_data_path = os.path.join(config['paths']['data_dir'], 'raw', 'raw_data.csv')
    df = pd.read_csv(raw_data_path)
    print(f"\n原始数据: {len(df)} 行")

    # 1. 删除缺失严重的行
    row_missing_threshold = config['preprocess']['missing']['row_threshold']
    missing_ratio = df.isnull().sum(axis=1) / len(df.columns)
    df = df[missing_ratio <= row_missing_threshold]
    print(f"删除缺失率>{row_missing_threshold}的行后: {len(df)} 行")

    # 2. 定义18个特征列
    financial_features = config['financial_features']
    non_financial_features = config['non_financial_features']
    all_features = financial_features + non_financial_features

    # 检查特征列缺失情况
    print("\n特征列缺失情况:")
    for feat in all_features:
        if feat in df.columns:
            missing_pct = df[feat].isnull().sum() / len(df) * 100
            print(f"  {feat:20s}: {missing_pct:6.2f}%")
        else:
            print(f"  {feat:20s}: 列不存在")

    # 3. 处理"研发人数占比"缺失问题
    # 由于Tushare可能没有此数据，我们使用研发营收比作为代理变量
    # 或者填充为行业均值
    if '研发人数占比' in df.columns and df['研发人数占比'].isnull().all():
        print("\n注意: '研发人数占比'全部缺失，使用研发营收比的归一化值作为代理")
        if '研发营收比' in df.columns:
            # 使用研发营收比的归一化值作为代理
            rd_ratio = df['研发营收比'].copy()
            rd_ratio_normalized = (rd_ratio - rd_ratio.min()) / (rd_ratio.max() - rd_ratio.min())
            df['研发人数占比'] = rd_ratio_normalized * 100  # 转换为百分比形式
        else:
            # 填充为中位数
            df['研发人数占比'] = 10.0  # 假设行业平均值为10%

    # 4. 处理"机构持股比例"缺失
    if '机构持股比例' in df.columns:
        # 用前十大股东持股比例的一定比例估算
        mask = df['机构持股比例'].isnull()
        if mask.sum() > 0:
            print(f"\n'机构持股比例'有{mask.sum()}个缺失值，使用前十大股东持股比例的50%估算")
            df.loc[mask, '机构持股比例'] = df.loc[mask, '前十大股东持股比例'] * 0.5

    # 5. 对剩余缺失值进行插值或删除
    # 先尝试前向填充（同一公司）
    df = df.sort_values(['ts_code', 'year'])
    for feat in all_features:
        if feat in df.columns:
            # 检查是否全部缺失
            if df[feat].isnull().all():
                # 全部缺失的列填充默认值
                if feat == '营业收入增长率':
                    df[feat] = 0.0  # 默认0增长
                elif feat == '机构持股比例':
                    df[feat] = df['前十大股东持股比例'] * 0.5  # 用前十大的50%估算
                elif feat == '研发人数占比':
                    df[feat] = 10.0  # 默认10%
                print(f"  '{feat}'全部缺失，已填充默认值")
            else:
                # 部分缺失的列用前后向填充
                df[feat] = df.groupby('ts_code')[feat].fillna(method='ffill')
                df[feat] = df.groupby('ts_code')[feat].fillna(method='bfill')

    # 删除仍然有缺失的行
    feature_cols = [f for f in all_features if f in df.columns]
    df = df.dropna(subset=feature_cols + ['market_value'])
    print(f"\n删除特征缺失行后: {len(df)} 行")

    # 6. Winsorize异常值处理
    if config['preprocess']['winsorize']['enabled']:
        print("\n执行Winsorize异常值处理...")
        lower = config['preprocess']['winsorize']['lower']
        upper = config['preprocess']['winsorize']['upper']

        for feat in feature_cols:
            df[feat] = winsorize_data(df[feat], lower=lower, upper=upper)

    # 7. 保存清洗后的数据
    interim_path = os.path.join(config['paths']['data_dir'], 'interim', 'cleaned_data.csv')
    os.makedirs(os.path.dirname(interim_path), exist_ok=True)
    df.to_csv(interim_path, index=False, encoding='utf-8-sig')
    print(f"\n清洗后数据已保存: {interim_path}")

    # 8. 构建四种特征组合
    print("\n构建四种特征组合...")

    # 基础列
    base_cols = ['ts_code', 'year', 'trade_date', 'period']

    # 8.1 财务指标组（12个）
    fin_features = [f for f in financial_features if f in df.columns]
    df_fin12 = df[base_cols + fin_features + ['market_value']].copy()
    fin12_path = os.path.join(config['paths']['data_dir'], 'features', 'X_fin12.csv')
    os.makedirs(os.path.dirname(fin12_path), exist_ok=True)
    df_fin12.to_csv(fin12_path, index=False, encoding='utf-8-sig')
    print(f"  财务指标组(12): {len(fin_features)} 个特征 -> {fin12_path}")

    # 8.2 非财务指标组（6个）
    non_fin_features = [f for f in non_financial_features if f in df.columns]
    df_non6 = df[base_cols + non_fin_features + ['market_value']].copy()
    non6_path = os.path.join(config['paths']['data_dir'], 'features', 'X_non6.csv')
    df_non6.to_csv(non6_path, index=False, encoding='utf-8-sig')
    print(f"  非财务指标组(6): {len(non_fin_features)} 个特征 -> {non6_path}")

    # 8.3 全部指标组（18个）
    all_feature_cols = fin_features + non_fin_features
    df_all18 = df[base_cols + all_feature_cols + ['market_value']].copy()
    all18_path = os.path.join(config['paths']['data_dir'], 'features', 'X_all18.csv')
    df_all18.to_csv(all18_path, index=False, encoding='utf-8-sig')
    print(f"  全部指标组(18): {len(all_feature_cols)} 个特征 -> {all18_path}")

    # 8.4 论文重要特征组（7个，用于对照）
    paper_important = config['paper_important_features']
    paper_imp_features = [f for f in paper_important if f in df.columns]
    df_paper_imp7 = df[base_cols + paper_imp_features + ['market_value']].copy()
    paper_imp7_path = os.path.join(config['paths']['data_dir'], 'features', 'X_paper_imp7.csv')
    df_paper_imp7.to_csv(paper_imp7_path, index=False, encoding='utf-8-sig')
    print(f"  论文重要特征组(7): {len(paper_imp_features)} 个特征 -> {paper_imp7_path}")

    print("\n" + "="*60)
    print("面板数据构建完成！")
    print("="*60)

    # 显示统计信息
    print("\n数据统计:")
    print(f"  样本数: {len(df)}")
    print(f"  股票数: {df['ts_code'].nunique()}")
    print(f"  年份范围: {df['year'].min()}-{df['year'].max()}")
    print(f"\n目标变量(market_value)统计:")
    print(df['market_value'].describe())

    return df


if __name__ == '__main__':
    # 加载配置
    config = load_config('config/config.yaml')

    # 构建面板数据
    df = clean_and_build_panel(config)

    print("\n面板数据构建脚本执行完成！")
