"""
步骤4: 前馈神经网络训练
使用4种特征组合训练FFNN模型
网络结构: 输入层 -> 32 -> 16 -> 1
激活函数: tanh
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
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


def build_ffnn_model(input_dim, config):
    """
    构建前馈神经网络模型
    """
    model = keras.Sequential([
        # 输入层
        layers.Input(shape=(input_dim,)),

        # 第一隐藏层: 32个神经元, tanh激活
        layers.Dense(
            config['ffnn']['hidden_layers'][0],
            activation=config['ffnn']['activation'],
            kernel_regularizer=keras.regularizers.l2(0.001)
        ),
        layers.Dropout(config['ffnn']['dropout_rate']),

        # 第二隐藏层: 16个神经元, tanh激活
        layers.Dense(
            config['ffnn']['hidden_layers'][1],
            activation=config['ffnn']['activation'],
            kernel_regularizer=keras.regularizers.l2(0.001)
        ),
        layers.Dropout(config['ffnn']['dropout_rate']),

        # 输出层: 1个神经元（市值预测）
        layers.Dense(1, activation='linear')
    ])

    return model


def train_ffnn_for_feature_group(data_path, group_name, config):
    """
    为特定特征组训练FFNN模型
    """
    print(f"\n{'='*60}")
    print(f"训练 {group_name} 的FFNN模型")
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

    # Min-Max归一化到[0,1]，然后映射到[-1,1]以匹配tanh
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

    # 映射到[-1, 1]以匹配tanh激活函数
    X_train_scaled = 2 * X_train_scaled - 1
    X_test_scaled = 2 * X_test_scaled - 1
    y_train_scaled = 2 * y_train_scaled - 1
    y_test_scaled = 2 * y_test_scaled - 1

    # 构建模型
    set_seed(config['split']['seed'])
    model = build_ffnn_model(X_train_scaled.shape[1], config)

    # 编译模型
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config['ffnn']['learning_rate']),
        loss='mean_squared_error',
        metrics=['mae', 'mse']
    )

    print("\n模型结构:")
    model.summary()

    # 设置回调函数
    model_save_path = os.path.join(
        config['paths']['outputs_dir'],
        'models',
        f'ffnn_{group_name}.h5'
    )
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=config['ffnn']['patience'],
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
    print("\n开始训练...")
    history = model.fit(
        X_train_scaled, y_train_scaled,
        epochs=config['ffnn']['epochs'],
        batch_size=config['ffnn']['batch_size'],
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
    )

    print(f"\n模型已保存: {model_save_path}")

    # 预测
    y_train_pred_scaled = model.predict(X_train_scaled, verbose=0).flatten()
    y_test_pred_scaled = model.predict(X_test_scaled, verbose=0).flatten()

    # 反归一化
    y_train_pred_scaled_01 = (y_train_pred_scaled + 1) / 2
    y_test_pred_scaled_01 = (y_test_pred_scaled + 1) / 2

    y_train_pred = scaler_y.inverse_transform(y_train_pred_scaled_01.reshape(-1, 1)).flatten()
    y_test_pred = scaler_y.inverse_transform(y_test_pred_scaled_01.reshape(-1, 1)).flatten()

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
        f'ffnn_{group_name}_metrics.csv'
    )
    save_metrics(metrics_dict, metrics_path)

    # 绘制训练历史
    plot_training_history(history, group_name, config)

    # 绘制预测对比图
    plot_predictions(y_test, y_test_pred, group_name, 'FFNN', config)

    return model, history, train_metrics, test_metrics


def plot_training_history(history, group_name, config):
    """
    绘制训练历史
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # 损失函数
    axes[0].plot(history.history['loss'], label='训练集损失', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='验证集损失', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title(f'FFNN-{group_name} 损失函数', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # MAE指标
    axes[1].plot(history.history['mae'], label='训练集MAE', linewidth=2)
    axes[1].plot(history.history['val_mae'], label='验证集MAE', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('MAE', fontsize=12)
    axes[1].set_title(f'FFNN-{group_name} MAE指标', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(
        config['paths']['outputs_dir'],
        'figures',
        f'ffnn_{group_name}_training_history.png'
    )
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"训练历史图已保存: {fig_path}")
    plt.close()


def plot_predictions(y_true, y_pred, group_name, model_type, config):
    """
    绘制预测对比图
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 时间序列对比
    x_axis = np.arange(len(y_true))
    axes[0].plot(x_axis, y_true, label='实际值', color='blue', linewidth=2, alpha=0.7)
    axes[0].plot(x_axis, y_pred, label='预测值', color='red', linewidth=2, alpha=0.7)
    axes[0].set_xlabel('样本索引', fontsize=12)
    axes[0].set_ylabel('市值', fontsize=12)
    axes[0].set_title(f'{model_type}-{group_name} 测试集预测对比', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # 散点图
    axes[1].scatter(y_true, y_pred, alpha=0.5, s=30)
    axes[1].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()],
                 'r--', linewidth=2, label='理想拟合线')
    axes[1].set_xlabel('实际值', fontsize=12)
    axes[1].set_ylabel('预测值', fontsize=12)
    axes[1].set_title(f'{model_type}-{group_name} 预测散点图', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(
        config['paths']['outputs_dir'],
        'figures',
        f'{model_type.lower()}_{group_name}_predictions.png'
    )
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"预测对比图已保存: {fig_path}")
    plt.close()


def train_all_ffnn_models(config):
    """
    训练所有4种特征组合的FFNN模型
    """
    print("\n" + "="*60)
    print("步骤4: 前馈神经网络训练（4种特征组合）")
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

        model, history, train_metrics, test_metrics = train_ffnn_for_feature_group(
            data_path, group_name, config
        )

        all_results[group_name] = {
            'model': model,
            'history': history,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics
        }

    # 汇总所有结果
    print("\n" + "="*60)
    print("FFNN模型训练完成 - 结果汇总")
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
        'ffnn_summary.csv'
    )
    summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')
    print(f"\n汇总结果已保存: {summary_path}")

    return all_results


if __name__ == '__main__':
    # 加载配置
    config = load_config('config/config.yaml')

    # 训练所有FFNN模型
    results = train_all_ffnn_models(config)

    print("\nFFNN训练脚本执行完成！")
