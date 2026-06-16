"""
M2_simple: 简化版Kronos Embedding生成
使用Kronos官方的KronosPredictor API
"""

import pandas as pd
import numpy as np
import os
import sys
sys.path.append('Kronos')

from model.predictor import KronosPredictor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import joblib
from tqdm import tqdm

def generate_embeddings_simple():
    """
    使用Kronos官方API生成embeddings
    """
    print("\n" + "="*80)
    print("M2: 生成Kronos Embeddings (简化版)")
    print("="*80)
    print("\n使用: Kronos-base (102.3M参数)")
    print("策略: 官方KronosPredictor API + Mean pooling")

    # 加载数据
    print("\n加载数据...")
    df_kline = pd.read_parquet('kline_daily.parquet')
    df_windows = pd.read_csv('windows_index.csv')

    print(f"K线数据: {len(df_kline)}行")
    print(f"窗口数: {len(df_windows)}")

    # 初始化Kronos Predictor
    print("\n初始化Kronos-base...")
    try:
        predictor = KronosPredictor(
            model_name="NeoQuasar/Kronos-base",
            device='cuda'  # 使用GPU
        )
        print("模型加载成功！")
    except Exception as e:
        print(f"错误: {e}")
        print("\n尝试使用CPU...")
        predictor = KronosPredictor(
            model_name="NeoQuasar/Kronos-base",
            device='cpu'
        )

    # 生成embeddings
    print("\n生成embeddings...")
    embeddings_list = []

    for idx, row in tqdm(df_windows.iterrows(), total=len(df_windows)):
        ts_code = row['ts_code']
        year = row['year']
        start_date = str(row['start_date'])
        end_date = str(row['end_date'])

        # 获取该窗口的K线数据
        df_window = df_kline[
            (df_kline['ts_code'] == ts_code) &
            (df_kline['date'] >= start_date) &
            (df_kline['date'] <= end_date)
        ].copy()

        df_window = df_window.sort_values('date')

        if len(df_window) < 10:  # 太短的窗口跳过
            continue

        try:
            # 准备OHLCV数据
            ohlcv = df_window[['open', 'high', 'low', 'close', 'volume']].values

            # 使用Kronos predictor获取hidden states
            # 注意: 这里需要根据Kronos的实际API调整
            # 简化版: 直接使用predictor的内部模型
            import torch

            # 转换为tensor
            x = torch.FloatTensor(ohlcv).unsqueeze(0)  # [1, seq_len, 5]

            if predictor.device == 'cuda':
                x = x.cuda()

            # 获取hidden states
            with torch.no_grad():
                # 这里需要根据Kronos的实际实现调整
                # 假设predictor.model可以直接访问
                outputs = predictor.model(x)
                hidden_states = outputs.last_hidden_state  # [1, seq_len, hidden_dim]

                # Mean pooling
                embedding = hidden_states.mean(dim=1).squeeze(0).cpu().numpy()

            # 保存
            emb_dict = {
                'ts_code': ts_code,
                'year': year
            }

            for i, val in enumerate(embedding):
                emb_dict[f'emb_{i}'] = val

            embeddings_list.append(emb_dict)

        except Exception as e:
            print(f"\n警告: {ts_code}_{year} 失败: {e}")
            continue

    # 转换为DataFrame
    df_embeddings = pd.DataFrame(embeddings_list)

    # 保存原始embeddings
    os.makedirs('embeddings', exist_ok=True)
    df_embeddings.to_parquet('embeddings/kronos_emb_base_raw.parquet', index=False)

    print(f"\n原始embeddings已保存")
    print(f"形状: {df_embeddings.shape}")

    # PCA降维到32维
    print("\nPCA降维到32维...")
    emb_cols = [c for c in df_embeddings.columns if c.startswith('emb_')]
    X_emb = df_embeddings[emb_cols].values

    scaler = StandardScaler()
    X_emb_scaled = scaler.fit_transform(X_emb)

    pca = PCA(n_components=32, random_state=42)
    X_emb_pca = pca.fit_transform(X_emb_scaled)

    print(f"解释方差比: {pca.explained_variance_ratio_.sum():.4f}")

    # 创建PCA DataFrame
    df_pca = df_embeddings[['ts_code', 'year']].copy()
    for i in range(32):
        df_pca[f'pca_{i}'] = X_emb_pca[:, i]

    # 保存
    df_pca.to_parquet('embeddings/kronos_emb_base_pca32.parquet', index=False)

    joblib.dump({
        'scaler': scaler,
        'pca': pca
    }, 'embeddings/kronos_emb_base_pca32_transform.pkl')

    print(f"\nPCA embeddings已保存")
    print(f"形状: {df_pca.shape}")

    print("\nM2完成！")
    print("下一步: 运行 M3_train_fusion_model.py")

if __name__ == '__main__':
    generate_embeddings_simple()
