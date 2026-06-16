"""
步骤3: 随机森林特征选择
使用随机森林计算特征重要性，筛选重要性>10%的特征
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from src.utils import *

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def perform_feature_selection(config):
    """
    使用随机森林进行特征选择
    """
    print("\n" + "="*60)
    print("步骤3: 随机森林特征选择")
    print("="*60)

    # 读取全部18个特征的数据
    all18_path = os.path.join(config['paths']['data_dir'], 'features', 'X_all18.csv')
    df = pd.read_csv(all18_path)
    print(f"\n读取数据: {len(df)} 行")

    # 准备特征和目标
    feature_cols = config['financial_features'] + config['non_financial_features']
    feature_cols = [f for f in feature_cols if f in df.columns]

    X = df[feature_cols].values
    y = df['market_value'].values

    print(f"特征数: {len(feature_cols)}")
    print(f"样本数: {len(X)}")

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=1 - config['split']['train_ratio'],
        random_state=config['split']['seed']
    )

    print(f"\n训练集: {len(X_train)} 样本")
    print(f"测试集: {len(X_test)} 样本")

    # 构建随机森林模型
    print("\n训练随机森林模型...")
    rf_params = config['feature_selection']['rf_params']
    rf_model = RandomForestRegressor(
        n_estimators=rf_params['n_estimators'],
        max_depth=rf_params['max_depth'],
        min_samples_split=rf_params['min_samples_split'],
        min_samples_leaf=rf_params['min_samples_leaf'],
        random_state=rf_params['random_state'],
        n_jobs=-1
    )

    rf_model.fit(X_train, y_train)
    print("模型训练完成！")

    # 获取特征重要性
    feature_importance = rf_model.feature_importances_

    # 创建特征重要性DataFrame
    importance_df = pd.DataFrame({
        '特征名称': feature_cols,
        '重要性得分': feature_importance
    }).sort_values('重要性得分', ascending=False)

    print("\n特征重要性排序:")
    print(importance_df.to_string(index=False))

    # 保存特征重要性
    importance_path = os.path.join(config['paths']['outputs_dir'], 'metrics', 'feature_importances.csv')
    os.makedirs(os.path.dirname(importance_path), exist_ok=True)
    importance_df.to_csv(importance_path, index=False, encoding='utf-8-sig')
    print(f"\n特征重要性已保存: {importance_path}")

    # 筛选重要性>10%的特征
    threshold = config['feature_selection']['rf_importance_threshold']
    selected_features = importance_df[importance_df['重要性得分'] > threshold]['特征名称'].tolist()

    print(f"\n重要性>{threshold}的特征 ({len(selected_features)}个):")
    for feat in selected_features:
        imp = importance_df[importance_df['特征名称'] == feat]['重要性得分'].values[0]
        print(f"  {feat:25s}: {imp:.4f} ({imp*100:.2f}%)")

    # 保存选中的特征列表
    selected_features_path = os.path.join(
        config['paths']['outputs_dir'],
        'metrics',
        f'selected_features_imp_gt_{int(threshold*100)}.txt'
    )
    with open(selected_features_path, 'w', encoding='utf-8') as f:
        for feat in selected_features:
            f.write(feat + '\n')
    print(f"\n选中特征列表已保存: {selected_features_path}")

    # 创建重要特征数据集
    base_cols = ['ts_code', 'year', 'trade_date', 'period']
    df_imp = df[base_cols + selected_features + ['market_value']].copy()
    imp_path = os.path.join(config['paths']['data_dir'], 'features', 'X_imp_rf.csv')
    df_imp.to_csv(imp_path, index=False, encoding='utf-8-sig')
    print(f"重要特征数据集已保存: {imp_path}")

    # 绘制特征重要性图
    print("\n绘制特征重要性图...")
    fig, ax = plt.subplots(figsize=(12, 8))

    # 绘制条形图
    colors = ['red' if x > threshold else 'steelblue' for x in importance_df['重要性得分']]
    ax.barh(importance_df['特征名称'], importance_df['重要性得分'], color=colors)

    # 添加阈值线
    ax.axvline(x=threshold, color='red', linestyle='--', linewidth=2, label=f'阈值={threshold}')

    ax.set_xlabel('重要性得分', fontsize=12)
    ax.set_title('随机森林特征重要性排序', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(config['paths']['outputs_dir'], 'figures', 'feature_importance_rf.png')
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"特征重要性图已保存: {fig_path}")
    plt.close()

    # 绘制相关系数热力图
    print("\n绘制特征相关系数热力图...")
    fig, ax = plt.subplots(figsize=(16, 14))

    correlation_matrix = df[feature_cols].corr()
    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax
    )

    ax.set_title('18个特征相关系数热力图', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()

    corr_fig_path = os.path.join(config['paths']['outputs_dir'], 'figures', 'correlation_heatmap.png')
    plt.savefig(corr_fig_path, dpi=300, bbox_inches='tight')
    print(f"相关系数热力图已保存: {corr_fig_path}")
    plt.close()

    # 评估模型性能
    print("\n评估随机森林模型性能...")
    y_train_pred = rf_model.predict(X_train)
    y_test_pred = rf_model.predict(X_test)

    train_metrics = calculate_metrics(y_train, y_train_pred)
    test_metrics = calculate_metrics(y_test, y_test_pred)

    print_metrics(train_metrics, "训练集")
    print_metrics(test_metrics, "测试集")

    print("\n" + "="*60)
    print("特征选择完成！")
    print("="*60)

    return selected_features, importance_df


if __name__ == '__main__':
    # 加载配置
    config = load_config('config/config.yaml')

    # 执行特征选择
    selected_features, importance_df = perform_feature_selection(config)

    print("\n特征选择脚本执行完成！")
