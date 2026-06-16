"""
实验1: 对齐论文的指标计算方式
关键问题: 论文的MAPE是在归一化空间还是原始空间计算的？
"""

import pandas as pd
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib
from tensorflow import keras

def calculate_metrics_both_spaces(y_true_norm, y_pred_norm, scaler_y, space_name):
    """
    在两个空间分别计算指标:
    1. 归一化空间 (Paper-metric)
    2. 原始空间 (Real-metric)
    """
    # 1. 归一化空间的指标 (论文很可能用的这个)
    mse_norm = np.mean((y_true_norm - y_pred_norm) ** 2)
    rmse_norm = np.sqrt(mse_norm)
    mae_norm = np.mean(np.abs(y_true_norm - y_pred_norm))
    mape_norm = np.mean(np.abs((y_true_norm - y_pred_norm) / (y_true_norm + 1e-10))) * 100

    # 2. 逆归一化到原始空间
    y_true_real = scaler_y.inverse_transform(y_true_norm.reshape(-1, 1)).flatten()
    y_pred_real = scaler_y.inverse_transform(y_pred_norm.reshape(-1, 1)).flatten()

    mse_real = np.mean((y_true_real - y_pred_real) ** 2)
    rmse_real = np.sqrt(mse_real)
    mae_real = np.mean(np.abs(y_true_real - y_pred_real))
    mape_real = np.mean(np.abs((y_true_real - y_pred_real) / (y_true_real + 1e-10))) * 100

    return {
        f'{space_name}_Paper_MSE': mse_norm,
        f'{space_name}_Paper_RMSE': rmse_norm,
        f'{space_name}_Paper_MAE': mae_norm,
        f'{space_name}_Paper_MAPE': mape_norm,
        f'{space_name}_Real_MSE': mse_real,
        f'{space_name}_Real_RMSE': rmse_real,
        f'{space_name}_Real_MAE': mae_real,
        f'{space_name}_Real_MAPE': mape_real,
    }


def experiment_1_ffnn():
    """实验1A: FFNN模型在两个空间的指标对比"""
    print("\n" + "="*80)
    print("实验1A: FFNN模型 - 归一化空间 vs 原始空间指标对比")
    print("="*80)

    config = load_config('config/config.yaml')

    results = []

    for group_name in ['fin12', 'non6', 'all18', 'paper_imp7']:
        print(f"\n处理特征组: {group_name}")

        # 加载数据
        X_path = os.path.join(config['paths']['data_dir'], 'features', f'X_{group_name}.csv')
        df = pd.read_csv(X_path)

        # 分离特征和目标变量
        exclude_cols = ['ts_code', 'year', 'trade_date', 'period', 'market_value']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        X = df[feature_cols].values
        y = df['market_value'].values

        # 划分训练测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )

        # 归一化 (使用训练集fit)
        scaler_X = MinMaxScaler(feature_range=(-1, 1))
        scaler_y = MinMaxScaler(feature_range=(0, 1))

        X_train_norm = scaler_X.fit_transform(X_train)
        X_test_norm = scaler_X.transform(X_test)
        y_train_norm = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
        y_test_norm = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

        # 加载模型
        model_path = os.path.join(config['paths']['outputs_dir'], 'models', f'ffnn_{group_name}.h5')
        if not os.path.exists(model_path):
            print(f"  模型文件不存在: {model_path}")
            continue

        model = keras.models.load_model(model_path)

        # 预测 (在归一化空间)
        y_train_pred_norm = model.predict(X_train_norm, verbose=0).flatten()
        y_test_pred_norm = model.predict(X_test_norm, verbose=0).flatten()

        # 计算两个空间的指标
        train_metrics = calculate_metrics_both_spaces(y_train_norm, y_train_pred_norm, scaler_y, 'Train')
        test_metrics = calculate_metrics_both_spaces(y_test_norm, y_test_pred_norm, scaler_y, 'Test')

        result = {'特征组': group_name}
        result.update(train_metrics)
        result.update(test_metrics)
        results.append(result)

        # 打印对比
        print(f"\n  {group_name} - 训练集:")
        print(f"    Paper-metric (归一化空间): MSE={train_metrics['Train_Paper_MSE']:.6f}, MAPE={train_metrics['Train_Paper_MAPE']:.2f}%")
        print(f"    Real-metric  (原始空间):   MSE={train_metrics['Train_Real_MSE']:.2e}, MAPE={train_metrics['Train_Real_MAPE']:.2f}%")

        print(f"\n  {group_name} - 测试集:")
        print(f"    Paper-metric (归一化空间): MSE={test_metrics['Test_Paper_MSE']:.6f}, MAPE={test_metrics['Test_Paper_MAPE']:.2f}%")
        print(f"    Real-metric  (原始空间):   MSE={test_metrics['Test_Real_MSE']:.2e}, MAPE={test_metrics['Test_Real_MAPE']:.2f}%")

    # 保存结果
    df_results = pd.DataFrame(results)
    output_path = 'experiments/results/exp1_ffnn_metric_comparison.csv'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_results.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n结果已保存: {output_path}")

    return df_results


def experiment_1_xgboost():
    """实验1B: XGBoost模型在两个空间的指标对比"""
    print("\n" + "="*80)
    print("实验1B: XGBoost模型 - 归一化空间 vs 原始空间指标对比")
    print("="*80)

    config = load_config('config/config.yaml')

    results = []

    for group_name in ['fin12', 'non6', 'all18', 'paper_imp7']:
        print(f"\n处理特征组: {group_name}")

        # 加载模型和scaler
        model_path = os.path.join(config['paths']['outputs_dir'], 'models', f'xgb_{group_name}.pkl')
        if not os.path.exists(model_path):
            print(f"  模型文件不存在: {model_path}")
            continue

        model_data = joblib.load(model_path)
        xgb_model = model_data['model']
        scaler_X = model_data['scaler_X']
        scaler_y = model_data['scaler_y']

        # 加载数据
        X_path = os.path.join(config['paths']['data_dir'], 'features', f'X_{group_name}.csv')
        df = pd.read_csv(X_path)

        # 分离特征和目标变量
        exclude_cols = ['ts_code', 'year', 'trade_date', 'period', 'market_value']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        X = df[feature_cols].values
        y = df['market_value'].values

        # 划分训练测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )

        # 归一化
        X_train_norm = scaler_X.transform(X_train)
        X_test_norm = scaler_X.transform(X_test)
        y_train_norm = scaler_y.transform(y_train.reshape(-1, 1)).flatten()
        y_test_norm = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

        # 预测 (在归一化空间)
        y_train_pred_norm = xgb_model.predict(X_train_norm)
        y_test_pred_norm = xgb_model.predict(X_test_norm)

        # 计算两个空间的指标
        train_metrics = calculate_metrics_both_spaces(y_train_norm, y_train_pred_norm, scaler_y, 'Train')
        test_metrics = calculate_metrics_both_spaces(y_test_norm, y_test_pred_norm, scaler_y, 'Test')

        result = {'特征组': group_name}
        result.update(train_metrics)
        result.update(test_metrics)
        results.append(result)

        # 打印对比
        print(f"\n  {group_name} - 训练集:")
        print(f"    Paper-metric (归一化空间): MSE={train_metrics['Train_Paper_MSE']:.6f}, MAPE={train_metrics['Train_Paper_MAPE']:.2f}%")
        print(f"    Real-metric  (原始空间):   MSE={train_metrics['Train_Real_MSE']:.2e}, MAPE={train_metrics['Train_Real_MAPE']:.2f}%")

        print(f"\n  {group_name} - 测试集:")
        print(f"    Paper-metric (归一化空间): MSE={test_metrics['Test_Paper_MSE']:.6f}, MAPE={test_metrics['Test_Paper_MAPE']:.2f}%")
        print(f"    Real-metric  (原始空间):   MSE={test_metrics['Test_Real_MSE']:.2e}, MAPE={test_metrics['Test_Real_MAPE']:.2f}%")

    # 保存结果
    df_results = pd.DataFrame(results)
    output_path = 'experiments/results/exp1_xgboost_metric_comparison.csv'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_results.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n结果已保存: {output_path}")

    return df_results


if __name__ == '__main__':
    print("\n" + "="*80)
    print("实验1: 指标计算空间对齐实验")
    print("目标: 找出论文的9.72% MAPE是在哪个空间计算的")
    print("="*80)

    # 实验1A: FFNN
    df_ffnn = experiment_1_ffnn()

    # 实验1B: XGBoost
    df_xgb = experiment_1_xgboost()

    print("\n" + "="*80)
    print("实验1完成！")
    print("="*80)
    print("\n关键发现:")
    print("1. 如果Paper-metric的MAPE接近论文的9-12%，说明论文是在归一化空间计算的")
    print("2. 如果Real-metric的MAPE接近论文的9-12%，说明论文是在原始空间计算的")
    print("3. 对比两个空间的MAPE差异，可以解释为什么复现结果差10-20倍")
