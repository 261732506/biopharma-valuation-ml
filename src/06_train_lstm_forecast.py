"""
步骤6: LSTM模型训练
使用18个特征预测未来5年行业总市值
三层LSTM + Dropout + 标准化
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from src.utils import *

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 设置随机种子
def set_seed(seed=42):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def create_lstm_sequences(data, lookback=5):
    """
    创建LSTM时间序列数据
    data: shape (n_samples, n_features+1), 最后一列为目标变量
    lookback: 使用过去几年的数据
    """
    X, y = [], []
    for i in range(len(data) - lookback):
        X.append(data[i:i+lookback, :-1])  # 特征
        y.append(data[i+lookback, -1])      # 目标（市值）
    return np.array(X), np.array(y)


def build_lstm_model(input_shape, config):
    """
    构建LSTM模型
    三层LSTM + Dropout
    """
    lstm_units = config['lstm']['lstm_units']
    dropout_rate = config['lstm']['dropout_rate']

    model = keras.Sequential([
        # 第一层LSTM
        layers.LSTM(
            lstm_units[0],
            return_sequences=True,
            input_shape=input_shape
        ),
        layers.Dropout(dropout_rate),

        # 第二层LSTM
        layers.LSTM(
            lstm_units[1],
            return_sequences=True
        ),
        layers.Dropout(dropout_rate),

        # 第三层LSTM
        layers.LSTM(
            lstm_units[2],
            return_sequences=False
        ),
        layers.Dropout(dropout_rate),

        # 全连接层
        layers.Dense(8, activation='relu'),

        # 输出层
        layers.Dense(1)
    ])

    return model


def train_lstm_model(config):
    """
    训练LSTM模型
    """
    print("\n" + "="*60)
    print("步骤6: LSTM模型训练（预测未来5年行业市值）")
    print("="*60)

    # 读取全部18个特征的数据
    all18_path = os.path.join(config['paths']['data_dir'], 'features', 'X_all18.csv')
    df = pd.read_csv(all18_path)
    print(f"\n原始数据: {len(df)} 行")

    # 按公司和年份排序
    df = df.sort_values(['ts_code', 'year'])

    # 准备特征和目标
    base_cols = ['ts_code', 'year', 'trade_date', 'period']
    feature_cols = [col for col in df.columns if col not in base_cols + ['market_value']]

    print(f"特征数: {len(feature_cols)}")
    print(f"特征列表: {feature_cols}")

    # 获取所有公司列表
    companies = df['ts_code'].unique()
    print(f"公司数: {len(companies)}")

    # 为每个公司构造时间序列
    lookback = config['lstm']['lookback']
    print(f"\nLookback窗口: {lookback} 年")

    all_sequences_X = []
    all_sequences_y = []
    company_data_map = {}  # 保存每个公司的完整数据用于未来预测

    for company in companies:
        company_df = df[df['ts_code'] == company].sort_values('year')

        if len(company_df) < lookback + 1:
            continue  # 跳过数据不足的公司

        # 提取特征和目标
        features = company_df[feature_cols].values
        target = company_df['market_value'].values.reshape(-1, 1)

        # 合并特征和目标
        data = np.hstack([features, target])

        # 标准化
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)

        # 保存公司数据和scaler用于未来预测
        company_data_map[company] = {
            'data_scaled': data_scaled,
            'scaler': scaler,
            'years': company_df['year'].values
        }

        # 创建序列
        X_seq, y_seq = create_lstm_sequences(data_scaled, lookback)

        all_sequences_X.append(X_seq)
        all_sequences_y.append(y_seq)

    # 合并所有序列
    X_all = np.vstack(all_sequences_X)
    y_all = np.concatenate(all_sequences_y)

    print(f"\n总序列数: {len(X_all)}")
    print(f"序列形状: {X_all.shape}")

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all,
        test_size=1 - config['split']['train_ratio'],
        random_state=config['split']['seed']
    )

    print(f"\n训练集: {len(X_train)} 序列")
    print(f"测试集: {len(X_test)} 序列")

    # 构建LSTM模型
    set_seed(config['split']['seed'])
    model = build_lstm_model(
        input_shape=(X_train.shape[1], X_train.shape[2]),
        config=config
    )

    # 编译模型
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config['lstm']['learning_rate']),
        loss='mean_squared_error',
        metrics=['mae', 'mse']
    )

    print("\n模型结构:")
    model.summary()

    # 设置回调函数
    model_save_path = os.path.join(
        config['paths']['outputs_dir'],
        'models',
        'lstm_model.h5'
    )
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=config['lstm']['patience'],
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            model_save_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=0
        )
    ]

    # 训练模型
    print("\n开始训练LSTM模型...")
    history = model.fit(
        X_train, y_train,
        epochs=config['lstm']['epochs'],
        batch_size=config['lstm']['batch_size'],
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
    )

    print(f"\n模型已保存: {model_save_path}")

    # 预测
    y_train_pred = model.predict(X_train, verbose=0).flatten()
    y_test_pred = model.predict(X_test, verbose=0).flatten()

    # 计算评估指标（标准化空间）
    train_metrics = calculate_metrics_with_r2(y_train, y_train_pred)
    test_metrics = calculate_metrics_with_r2(y_test, y_test_pred)

    print_metrics(train_metrics, "LSTM - 训练集")
    print_metrics(test_metrics, "LSTM - 测试集")

    # 保存指标
    metrics_dict = {
        'train': train_metrics,
        'test': test_metrics
    }
    metrics_path = os.path.join(
        config['paths']['outputs_dir'],
        'metrics',
        'lstm_metrics.csv'
    )
    save_metrics(metrics_dict, metrics_path)

    # 绘制训练历史
    plot_lstm_training_history(history, config)

    # 绘制预测对比
    plot_lstm_predictions(y_test, y_test_pred, config)

    # 预测未来5年行业市值
    forecast_industry_market_value(model, company_data_map, config)

    return model, history, train_metrics, test_metrics


def plot_lstm_training_history(history, config):
    """
    绘制LSTM训练历史
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # 损失函数
    axes[0].plot(history.history['loss'], label='训练集损失', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='验证集损失', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('LSTM 损失函数', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # MAE指标
    axes[1].plot(history.history['mae'], label='训练集MAE', linewidth=2)
    axes[1].plot(history.history['val_mae'], label='验证集MAE', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('MAE', fontsize=12)
    axes[1].set_title('LSTM MAE指标', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(
        config['paths']['outputs_dir'],
        'figures',
        'lstm_training_history.png'
    )
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"训练历史图已保存: {fig_path}")
    plt.close()


def plot_lstm_predictions(y_true, y_pred, config):
    """
    绘制LSTM预测对比图
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 时间序列对比
    x_axis = np.arange(len(y_true))
    axes[0].plot(x_axis, y_true, label='实际值', color='blue', linewidth=2, alpha=0.7)
    axes[0].plot(x_axis, y_pred, label='预测值', color='red', linewidth=2, alpha=0.7)
    axes[0].set_xlabel('样本索引', fontsize=12)
    axes[0].set_ylabel('市值（标准化）', fontsize=12)
    axes[0].set_title('LSTM 测试集预测对比', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # 散点图
    axes[1].scatter(y_true, y_pred, alpha=0.5, s=30)
    axes[1].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()],
                 'r--', linewidth=2, label='理想拟合线')
    axes[1].set_xlabel('实际值', fontsize=12)
    axes[1].set_ylabel('预测值', fontsize=12)
    axes[1].set_title('LSTM 预测散点图', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(
        config['paths']['outputs_dir'],
        'figures',
        'lstm_predictions.png'
    )
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"预测对比图已保存: {fig_path}")
    plt.close()


def forecast_industry_market_value(model, company_data_map, config):
    """
    预测未来5年行业总市值
    """
    print("\n" + "="*60)
    print("预测未来5年行业总市值")
    print("="*60)

    forecast_years = config['lstm']['forecast_years']
    lookback = config['lstm']['lookback']

    # 对每个公司预测未来5年
    company_forecasts = {}

    for company, data_dict in company_data_map.items():
        data_scaled = data_dict['data_scaled']
        scaler = data_dict['scaler']

        if len(data_scaled) < lookback:
            continue

        # 使用最近lookback年的数据
        last_sequence = data_scaled[-lookback:, :-1]  # 只用特征，不用目标
        last_sequence = last_sequence.reshape(1, lookback, -1)

        # 递归预测（简化版：假设特征保持最后一年的值）
        predictions = []
        current_seq = last_sequence.copy()

        for _ in range(forecast_years):
            # 预测下一年市值
            next_pred = model.predict(current_seq, verbose=0)[0, 0]
            predictions.append(next_pred)

            # 更新序列（滚动窗口）
            # 简化处理：使用最后一年的特征值
            next_features = current_seq[0, -1, :].reshape(1, 1, -1)
            current_seq = np.concatenate([current_seq[:, 1:, :], next_features], axis=1)

        # 反标准化（只反标准化市值列）
        predictions_array = np.array(predictions).reshape(-1, 1)

        # 创建一个完整的数组用于反标准化
        dummy_features = np.zeros((len(predictions), data_scaled.shape[1] - 1))
        full_data = np.hstack([dummy_features, predictions_array])

        # 反标准化
        full_data_inverse = scaler.inverse_transform(full_data)
        market_values = full_data_inverse[:, -1]

        company_forecasts[company] = market_values

    # 计算行业总市值
    forecast_df = pd.DataFrame(company_forecasts).T
    forecast_df.columns = [f'{2023+i}年' for i in range(forecast_years)]

    industry_total = forecast_df.sum(axis=0)

    print("\n未来5年行业总市值预测:")
    for year, value in industry_total.items():
        print(f"  {year}: {value:,.2f} 万元")

    # 保存预测结果
    forecast_path = os.path.join(
        config['paths']['outputs_dir'],
        'metrics',
        'lstm_future_forecast.csv'
    )
    industry_total_df = pd.DataFrame({
        '年份': industry_total.index,
        '行业总市值': industry_total.values
    })
    industry_total_df.to_csv(forecast_path, index=False, encoding='utf-8-sig')
    print(f"\n预测结果已保存: {forecast_path}")

    # 绘制未来预测曲线
    plot_future_forecast(industry_total, config)


def plot_future_forecast(forecast_series, config):
    """
    绘制未来预测曲线
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    years = [int(year.replace('年', '')) for year in forecast_series.index]
    values = forecast_series.values

    ax.plot(years, values, marker='o', linewidth=2, markersize=8,
            color='red', label='预测市值')

    ax.set_xlabel('年份', fontsize=12)
    ax.set_ylabel('行业总市值（万元）', fontsize=12)
    ax.set_title('未来5年医药制造业市值预测', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # 添加数值标签
    for year, value in zip(years, values):
        ax.text(year, value, f'{value:,.0f}',
                ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    fig_path = os.path.join(
        config['paths']['outputs_dir'],
        'figures',
        'lstm_future_forecast.png'
    )
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"未来预测图已保存: {fig_path}")
    plt.close()


if __name__ == '__main__':
    # 加载配置
    config = load_config('config/config.yaml')

    # 训练LSTM模型
    model, history, train_metrics, test_metrics = train_lstm_model(config)

    print("\nLSTM训练脚本执行完成！")
