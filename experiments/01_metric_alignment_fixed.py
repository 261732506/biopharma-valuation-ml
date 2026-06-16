"""
实验1（修正版）: 对齐论文的指标计算方式
关键发现: 论文的MAPE很可能是在归一化空间计算的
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

def calculate_metrics_safe(y_true, y_pred, space_name):
    """
    安全计算指标，避免除零和异常值
    """
    # 基本指标
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))

    # MAPE计算 - 避免除零
    mask = np.abs(y_true) > 1e-10  # 过滤接近零的值
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan

    return {
        f'{space_name}_MSE': mse,
        f'{space_name}_RMSE': rmse,
        f'{space_name}_MAE': mae,
        f'{space_name}_MAPE': mape,
    }


def run_experiment():
    """运行完整实验"""
    print("\n" + "="*80)
    print("实验1: 指标计算空间对齐实验（修正版）")
    print("="*80)

    config = load_config('config/config.yaml')

    all_results = []

    # 处理FFNN模型
    print("\n" + "="*80)
    print("Part A: FFNN模型")
    print("="*80)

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

        # 归一化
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

        # 预测
        y_train_pred_norm = model.predict(X_train_norm, verbose=0).flatten()
        y_test_pred_norm = model.predict(X_test_norm, verbose=0).flatten()

        # 逆归一化到原始空间
        y_train_pred_real = scaler_y.inverse_transform(y_train_pred_norm.reshape(-1, 1)).flatten()
        y_test_pred_real = scaler_y.inverse_transform(y_test_pred_norm.reshape(-1, 1)).flatten()

        # 计算两个空间的指标
        train_norm_metrics = calculate_metrics_safe(y_train_norm, y_train_pred_norm, 'Train_Norm')
        test_norm_metrics = calculate_metrics_safe(y_test_norm, y_test_pred_norm, 'Test_Norm')
        train_real_metrics = calculate_metrics_safe(y_train, y_train_pred_real, 'Train_Real')
        test_real_metrics = calculate_metrics_safe(y_test, y_test_pred_real, 'Test_Real')

        result = {
            '模型': 'FFNN',
            '特征组': group_name,
        }
        result.update(train_norm_metrics)
        result.update(test_norm_metrics)
        result.update(train_real_metrics)
        result.update(test_real_metrics)
        all_results.append(result)

        # 打印对比
        print(f"\n  【归一化空间】(论文可能用的这个)")
        print(f"    训练集: MSE={test_norm_metrics['Test_Norm_MSE']:.6f}, MAPE={test_norm_metrics['Test_Norm_MAPE']:.2f}%")
        print(f"    测试集: MSE={test_norm_metrics['Test_Norm_MSE']:.6f}, MAPE={test_norm_metrics['Test_Norm_MAPE']:.2f}%")
        print(f"\n  【原始空间】(真实市值)")
        print(f"    训练集: MSE={train_real_metrics['Train_Real_MSE']:.2e}, MAPE={train_real_metrics['Train_Real_MAPE']:.2f}%")
        print(f"    测试集: MSE={test_real_metrics['Test_Real_MSE']:.2e}, MAPE={test_real_metrics['Test_Real_MAPE']:.2f}%")

    # 处理XGBoost模型
    print("\n" + "="*80)
    print("Part B: XGBoost模型")
    print("="*80)

    for group_name in ['fin12', 'non6', 'all18', 'paper_imp7']:
        print(f"\n处理特征组: {group_name}")

        # 加载模型
        model_path = os.path.join(config['paths']['outputs_dir'], 'models', f'xgb_{group_name}.pkl')
        if not os.path.exists(model_path):
            print(f"  模型文件不存在: {model_path}")
            continue

        model_data = joblib.load(model_path)
        xgb_model = model_data['model']
        scaler_X_saved = model_data['scaler_X']
        scaler_y_saved = model_data['scaler_y']

        # 检查是否有特征选择
        if 'selected_features' in model_data:
            selected_features = model_data['selected_features']
            print(f"  使用了特征选择，选中{len(selected_features)}个特征")
        else:
            selected_features = None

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
        X_train_norm = scaler_X_saved.transform(X_train)
        X_test_norm = scaler_X_saved.transform(X_test)
        y_train_norm = scaler_y_saved.transform(y_train.reshape(-1, 1)).flatten()
        y_test_norm = scaler_y_saved.transform(y_test.reshape(-1, 1)).flatten()

        # 如果有特征选择，应用它
        if selected_features is not None:
            X_train_norm = X_train_norm[:, selected_features]
            X_test_norm = X_test_norm[:, selected_features]

        # 预测
        y_train_pred_norm = xgb_model.predict(X_train_norm)
        y_test_pred_norm = xgb_model.predict(X_test_norm)

        # 逆归一化到原始空间
        y_train_pred_real = scaler_y_saved.inverse_transform(y_train_pred_norm.reshape(-1, 1)).flatten()
        y_test_pred_real = scaler_y_saved.inverse_transform(y_test_pred_norm.reshape(-1, 1)).flatten()

        # 计算两个空间的指标
        train_norm_metrics = calculate_metrics_safe(y_train_norm, y_train_pred_norm, 'Train_Norm')
        test_norm_metrics = calculate_metrics_safe(y_test_norm, y_test_pred_norm, 'Test_Norm')
        train_real_metrics = calculate_metrics_safe(y_train, y_train_pred_real, 'Train_Real')
        test_real_metrics = calculate_metrics_safe(y_test, y_test_pred_real, 'Test_Real')

        result = {
            '模型': 'XGBoost',
            '特征组': group_name,
        }
        result.update(train_norm_metrics)
        result.update(test_norm_metrics)
        result.update(train_real_metrics)
        result.update(test_real_metrics)
        all_results.append(result)

        # 打印对比
        print(f"\n  【归一化空间】(论文可能用的这个)")
        print(f"    训练集: MSE={train_norm_metrics['Train_Norm_MSE']:.6f}, MAPE={train_norm_metrics['Train_Norm_MAPE']:.2f}%")
        print(f"    测试集: MSE={test_norm_metrics['Test_Norm_MSE']:.6f}, MAPE={test_norm_metrics['Test_Norm_MAPE']:.2f}%")
        print(f"\n  【原始空间】(真实市值)")
        print(f"    训练集: MSE={train_real_metrics['Train_Real_MSE']:.2e}, MAPE={train_real_metrics['Train_Real_MAPE']:.2f}%")
        print(f"    测试集: MSE={test_real_metrics['Test_Real_MSE']:.2e}, MAPE={test_real_metrics['Test_Real_MAPE']:.2f}%")

    # 保存结果
    df_results = pd.DataFrame(all_results)
    output_path = 'experiments/results/exp1_metric_comparison_fixed.csv'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_results.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n结果已保存: {output_path}")

    # 生成对比表格
    print("\n" + "="*80)
    print("关键发现总结")
    print("="*80)

    print("\n【论文结果】")
    print("FFNN non6: 测试集MAPE = 9.72%")
    print("XGBoost non6: 测试集MAPE = 9.72%")

    print("\n【本次复现 - 归一化空间】")
    for _, row in df_results.iterrows():
        if row['特征组'] == 'non6':
            print(f"{row['模型']} non6: 测试集MAPE = {row['Test_Norm_MAPE']:.2f}%")

    print("\n【本次复现 - 原始空间】")
    for _, row in df_results.iterrows():
        if row['特征组'] == 'non6':
            print(f"{row['模型']} non6: 测试集MAPE = {row['Test_Real_MAPE']:.2f}%")

    print("\n结论:")
    print("如果归一化空间的MAPE接近9-12%，说明论文是在归一化空间计算的")
    print("如果原始空间的MAPE接近9-12%，说明论文是在原始空间计算的")

    return df_results


if __name__ == '__main__':
    df_results = run_experiment()
