"""
实验2: 对全部数据一起归一化（对齐论文做法）
关键假设: 论文可能是"先全量归一化，再切70/30"
"""

import pandas as pd
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow import keras
from xgboost import XGBRegressor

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


def train_ffnn_with_full_normalization(X, y, group_name):
    """
    使用全量归一化策略训练FFNN
    """
    print(f"\n{'='*60}")
    print(f"FFNN - {group_name} (全量归一化)")
    print(f"{'='*60}")

    # 关键：先对全部数据归一化
    scaler_X = MinMaxScaler(feature_range=(-1, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))

    X_norm = scaler_X.fit_transform(X)
    y_norm = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

    # 然后再划分训练测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y_norm, test_size=0.3, random_state=42
    )

    print(f"训练集: {len(X_train)} 样本")
    print(f"测试集: {len(X_test)} 样本")

    # 构建模型
    model = keras.Sequential([
        keras.layers.Input(shape=(X.shape[1],)),
        keras.layers.Dense(32, activation='tanh',
                          kernel_regularizer=keras.regularizers.l2(0.001)),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(16, activation='tanh',
                          kernel_regularizer=keras.regularizers.l2(0.001)),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1, activation='linear')
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mean_squared_error',
        metrics=['mae', 'mse']
    )

    # 训练
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=20,
        restore_best_weights=True
    )

    history = model.fit(
        X_train, y_train,
        epochs=200,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stopping],
        verbose=0
    )

    # 预测（在归一化空间）
    y_train_pred = model.predict(X_train, verbose=0).flatten()
    y_test_pred = model.predict(X_test, verbose=0).flatten()

    # 计算归一化空间的指标
    train_metrics_norm = calculate_metrics(y_train, y_train_pred)
    test_metrics_norm = calculate_metrics(y_test, y_test_pred)

    # 逆归一化到原始空间
    y_train_real = scaler_y.inverse_transform(y_train.reshape(-1, 1)).flatten()
    y_test_real = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_train_pred_real = scaler_y.inverse_transform(y_train_pred.reshape(-1, 1)).flatten()
    y_test_pred_real = scaler_y.inverse_transform(y_test_pred.reshape(-1, 1)).flatten()

    # 计算原始空间的指标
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
        'train_norm': train_metrics_norm,
        'test_norm': test_metrics_norm,
        'train_real': train_metrics_real,
        'test_real': test_metrics_real,
    }


def train_xgboost_with_full_normalization(X, y, group_name):
    """
    使用全量归一化策略训练XGBoost
    """
    print(f"\n{'='*60}")
    print(f"XGBoost - {group_name} (全量归一化)")
    print(f"{'='*60}")

    # 关键：先对全部数据归一化
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))

    X_norm = scaler_X.fit_transform(X)
    y_norm = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

    # 然后再划分训练测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y_norm, test_size=0.3, random_state=42
    )

    print(f"训练集: {len(X_train)} 样本")
    print(f"测试集: {len(X_test)} 样本")

    # 构建模型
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

    # 训练
    model.fit(X_train, y_train, verbose=False)

    # 预测（在归一化空间）
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # 计算归一化空间的指标
    train_metrics_norm = calculate_metrics(y_train, y_train_pred)
    test_metrics_norm = calculate_metrics(y_test, y_test_pred)

    # 逆归一化到原始空间
    y_train_real = scaler_y.inverse_transform(y_train.reshape(-1, 1)).flatten()
    y_test_real = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_train_pred_real = scaler_y.inverse_transform(y_train_pred.reshape(-1, 1)).flatten()
    y_test_pred_real = scaler_y.inverse_transform(y_test_pred.reshape(-1, 1)).flatten()

    # 计算原始空间的指标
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
        'train_norm': train_metrics_norm,
        'test_norm': test_metrics_norm,
        'train_real': train_metrics_real,
        'test_real': test_metrics_real,
    }


def run_experiment():
    """运行实验2"""
    print("\n" + "="*80)
    print("实验2: 全量归一化策略（对齐论文）")
    print("="*80)
    print("\n假设: 论文可能是'先对全部475个样本归一化，再切70/30'")
    print("对比: 标准做法是'先切70/30，再用训练集fit scaler'")

    config = load_config('config/config.yaml')

    results = []

    for group_name in ['fin12', 'non6', 'all18', 'paper_imp7']:
        print(f"\n\n{'#'*80}")
        print(f"# 特征组: {group_name}")
        print(f"{'#'*80}")

        # 加载数据
        X_path = os.path.join(config['paths']['data_dir'], 'features', f'X_{group_name}.csv')
        df = pd.read_csv(X_path)

        # 分离特征和目标变量
        exclude_cols = ['ts_code', 'year', 'trade_date', 'period', 'market_value']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        X = df[feature_cols].values
        y = df['market_value'].values

        print(f"\n数据: {len(X)} 样本, {X.shape[1]} 特征")

        # 训练FFNN
        ffnn_results = train_ffnn_with_full_normalization(X, y, group_name)

        # 训练XGBoost
        xgb_results = train_xgboost_with_full_normalization(X, y, group_name)

        # 保存结果
        results.append({
            '特征组': group_name,
            '模型': 'FFNN',
            '训练集MSE(归一化)': ffnn_results['train_norm']['MSE'],
            '测试集MSE(归一化)': ffnn_results['test_norm']['MSE'],
            '训练集MAPE(归一化)': ffnn_results['train_norm']['MAPE'],
            '测试集MAPE(归一化)': ffnn_results['test_norm']['MAPE'],
            '训练集MSE(原始)': ffnn_results['train_real']['MSE'],
            '测试集MSE(原始)': ffnn_results['test_real']['MSE'],
            '训练集MAPE(原始)': ffnn_results['train_real']['MAPE'],
            '测试集MAPE(原始)': ffnn_results['test_real']['MAPE'],
        })

        results.append({
            '特征组': group_name,
            '模型': 'XGBoost',
            '训练集MSE(归一化)': xgb_results['train_norm']['MSE'],
            '测试集MSE(归一化)': xgb_results['test_norm']['MSE'],
            '训练集MAPE(归一化)': xgb_results['train_norm']['MAPE'],
            '测试集MAPE(归一化)': xgb_results['test_norm']['MAPE'],
            '训练集MSE(原始)': xgb_results['train_real']['MSE'],
            '测试集MSE(原始)': xgb_results['test_real']['MSE'],
            '训练集MAPE(原始)': xgb_results['train_real']['MAPE'],
            '测试集MAPE(原始)': xgb_results['test_real']['MAPE'],
        })

    # 保存结果
    df_results = pd.DataFrame(results)
    output_path = 'experiments/results/exp2_full_normalization.csv'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_results.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n\n结果已保存: {output_path}")

    # 生成对比表格
    print("\n" + "="*80)
    print("关键对比：论文 vs 实验2（全量归一化）")
    print("="*80)

    print("\n【论文结果 - 归一化空间】")
    print("FFNN non6:    测试集MSE = 0.0034, MAPE = 9.72%")
    print("XGBoost non6: 测试集MSE = 0.0034, MAPE = 9.72%")

    print("\n【实验2结果 - 归一化空间】")
    for _, row in df_results.iterrows():
        if row['特征组'] == 'non6':
            print(f"{row['模型']} non6: 测试集MSE = {row['测试集MSE(归一化)']:.6f}, MAPE = {row['测试集MAPE(归一化)']:.2f}%")

    print("\n结论:")
    print("如果实验2的MSE接近0.003-0.008，说明全量归一化是关键！")
    print("如果实验2的MSE仍然>0.1，说明还有其他因素（如超参数、数据预处理等）")

    return df_results


if __name__ == '__main__':
    df_results = run_experiment()
