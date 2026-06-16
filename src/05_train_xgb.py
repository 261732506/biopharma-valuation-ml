"""
步骤5: XGBoost模型训练
使用4种特征组合训练XGBoost模型
对特征空间较大的组使用SelectFromModel进行特征筛选
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectFromModel
import joblib
from src.utils import *

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def train_xgboost_for_feature_group(data_path, group_name, config):
    """
    为特定特征组训练XGBoost模型
    """
    print(f"\n{'='*60}")
    print(f"训练 {group_name} 的XGBoost模型")
    print(f"{'='*60}")

    # 读取数据
    df = pd.read_csv(data_path)
    print(f"数据: {len(df)} 行")

    # 准备特征和目标
    base_cols = ['ts_code', 'year', 'trade_date', 'period', 'market_value']
    feature_cols = [col for col in df.columns if col not in base_cols]

    X = df[feature_cols].values
    y = df['market_value'].values

    print(f"特征数: {len(feature_cols)}")
    print(f"特征列表: {feature_cols}")

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=1 - config['split']['train_ratio'],
        random_state=config['split']['seed']
    )

    print(f"\n训练集: {len(X_train)} 样本")
    print(f"测试集: {len(X_test)} 样本")

    # Min-Max归一化到[0,1]
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

    # 特征选择（对于大特征空间）
    use_feature_selection = config['xgboost']['use_feature_selection']
    selected_features = None

    if use_feature_selection and len(feature_cols) >= 12:
        print("\n执行特征选择（SelectFromModel）...")

        # 使用XGBoost进行特征选择
        selector = SelectFromModel(
            XGBRegressor(
                n_estimators=50,
                max_depth=3,
                random_state=config['split']['seed']
            ),
            threshold='median'
        )

        X_train_selected = selector.fit_transform(X_train_scaled, y_train_scaled)
        X_test_selected = selector.transform(X_test_scaled)

        # 获取选中的特征
        selected_mask = selector.get_support()
        selected_features = [f for f, m in zip(feature_cols, selected_mask) if m]

        print(f"选中特征数: {len(selected_features)}/{len(feature_cols)}")
        print(f"选中特征: {selected_features}")

        X_train_final = X_train_selected
        X_test_final = X_test_selected
    else:
        print("\n不执行特征选择")
        X_train_final = X_train_scaled
        X_test_final = X_test_scaled

    # 构建XGBoost模型
    xgb_params = config['xgboost']
    xgb_model = XGBRegressor(
        objective='reg:squarederror',
        n_estimators=xgb_params['n_estimators'],
        max_depth=xgb_params['max_depth'],
        learning_rate=xgb_params['learning_rate'],
        subsample=xgb_params['subsample'],
        colsample_bytree=xgb_params['colsample_bytree'],
        reg_alpha=xgb_params['reg_alpha'],
        reg_lambda=xgb_params['reg_lambda'],
        random_state=xgb_params['random_state'],
        n_jobs=-1
    )

    print("\n开始训练XGBoost模型...")
    xgb_model.fit(
        X_train_final, y_train_scaled,
        eval_set=[(X_train_final, y_train_scaled), (X_test_final, y_test_scaled)],
        verbose=False
    )

    print("训练完成！")

    # 保存模型
    model_save_path = os.path.join(
        config['paths']['outputs_dir'],
        'models',
        f'xgb_{group_name}.pkl'
    )
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    joblib.dump({
        'model': xgb_model,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'selected_features': selected_features,
        'feature_cols': feature_cols
    }, model_save_path)
    print(f"模型已保存: {model_save_path}")

    # 预测
    y_train_pred_scaled = xgb_model.predict(X_train_final)
    y_test_pred_scaled = xgb_model.predict(X_test_final)

    # 反归一化
    y_train_pred = scaler_y.inverse_transform(y_train_pred_scaled.reshape(-1, 1)).flatten()
    y_test_pred = scaler_y.inverse_transform(y_test_pred_scaled.reshape(-1, 1)).flatten()

    # 计算评估指标
    train_metrics = calculate_metrics(y_train, y_train_pred)
    test_metrics = calculate_metrics(y_test, y_test_pred)

    print_metrics(train_metrics, f"{group_name} - 训练集")
    print_metrics(test_metrics, f"{group_name} - 测试集")

    # 保存指标
    metrics_dict = {
        'train': train_metrics,
        'test': test_metrics
    }
    metrics_path = os.path.join(
        config['paths']['outputs_dir'],
        'metrics',
        f'xgb_{group_name}_metrics.csv'
    )
    save_metrics(metrics_dict, metrics_path)

    # 绘制特征重要性
    if selected_features is None:
        plot_xgb_feature_importance(xgb_model, feature_cols, group_name, config)
    else:
        plot_xgb_feature_importance(xgb_model, selected_features, group_name, config)

    # 绘制预测对比图
    plot_xgb_predictions(y_test, y_test_pred, group_name, config)

    return xgb_model, train_metrics, test_metrics


def plot_xgb_feature_importance(model, feature_names, group_name, config):
    """
    绘制XGBoost特征重要性
    """
    importance_dict = model.get_booster().get_score(importance_type='gain')

    # 映射F0, F1... 到实际特征名
    importance_data = []
    for i, feat_name in enumerate(feature_names):
        f_key = f'f{i}'
        if f_key in importance_dict:
            importance_data.append({
                '特征': feat_name,
                '重要性': importance_dict[f_key]
            })

    if not importance_data:
        print("无特征重要性数据")
        return

    importance_df = pd.DataFrame(importance_data).sort_values('重要性', ascending=False)

    fig, ax = plt.subplots(figsize=(12, max(6, len(importance_df) * 0.3)))
    ax.barh(importance_df['特征'], importance_df['重要性'], color='steelblue')
    ax.set_xlabel('重要性（Gain）', fontsize=12)
    ax.set_title(f'XGBoost-{group_name} 特征重要性', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(
        config['paths']['outputs_dir'],
        'figures',
        f'xgb_{group_name}_feature_importance.png'
    )
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"特征重要性图已保存: {fig_path}")
    plt.close()


def plot_xgb_predictions(y_true, y_pred, group_name, config):
    """
    绘制XGBoost预测对比图
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 时间序列对比
    x_axis = np.arange(len(y_true))
    axes[0].plot(x_axis, y_true, label='实际值', color='blue', linewidth=2, alpha=0.7)
    axes[0].plot(x_axis, y_pred, label='预测值', color='red', linewidth=2, alpha=0.7)
    axes[0].set_xlabel('样本索引', fontsize=12)
    axes[0].set_ylabel('市值', fontsize=12)
    axes[0].set_title(f'XGBoost-{group_name} 测试集预测对比', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # 散点图
    axes[1].scatter(y_true, y_pred, alpha=0.5, s=30)
    axes[1].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()],
                 'r--', linewidth=2, label='理想拟合线')
    axes[1].set_xlabel('实际值', fontsize=12)
    axes[1].set_ylabel('预测值', fontsize=12)
    axes[1].set_title(f'XGBoost-{group_name} 预测散点图', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(
        config['paths']['outputs_dir'],
        'figures',
        f'xgb_{group_name}_predictions.png'
    )
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"预测对比图已保存: {fig_path}")
    plt.close()


def train_all_xgboost_models(config):
    """
    训练所有4种特征组合的XGBoost模型
    """
    print("\n" + "="*60)
    print("步骤5: XGBoost模型训练（4种特征组合）")
    print("="*60)

    feature_groups = {
        'fin12': os.path.join(config['paths']['data_dir'], 'features', 'X_fin12.csv'),
        'non6': os.path.join(config['paths']['data_dir'], 'features', 'X_non6.csv'),
        'all18': os.path.join(config['paths']['data_dir'], 'features', 'X_all18.csv'),
        'paper_imp7': os.path.join(config['paths']['data_dir'], 'features', 'X_paper_imp7.csv'),
    }

    all_results = {}

    for group_name, data_path in feature_groups.items():
        if not os.path.exists(data_path):
            print(f"\n警告: {data_path} 不存在，跳过")
            continue

        model, train_metrics, test_metrics = train_xgboost_for_feature_group(
            data_path, group_name, config
        )

        all_results[group_name] = {
            'model': model,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics
        }

    # 汇总所有结果
    print("\n" + "="*60)
    print("XGBoost模型训练完成 - 结果汇总")
    print("="*60)

    summary_data = []
    for group_name, results in all_results.items():
        summary_data.append({
            '特征组': group_name,
            '训练集MSE': results['train_metrics']['MSE'],
            '训练集RMSE': results['train_metrics']['RMSE'],
            '训练集MAE': results['train_metrics']['MAE'],
            '训练集MAPE': results['train_metrics']['MAPE'],
            '测试集MSE': results['test_metrics']['MSE'],
            '测试集RMSE': results['test_metrics']['RMSE'],
            '测试集MAE': results['test_metrics']['MAE'],
            '测试集MAPE': results['test_metrics']['MAPE'],
        })

    summary_df = pd.DataFrame(summary_data)
    print("\n" + summary_df.to_string(index=False))

    # 保存汇总结果
    summary_path = os.path.join(
        config['paths']['outputs_dir'],
        'metrics',
        'xgboost_summary.csv'
    )
    summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')
    print(f"\n汇总结果已保存: {summary_path}")

    return all_results


if __name__ == '__main__':
    # 加载配置
    config = load_config('config/config.yaml')

    # 训练所有XGBoost模型
    results = train_all_xgboost_models(config)

    print("\nXGBoost训练脚本执行完成！")
