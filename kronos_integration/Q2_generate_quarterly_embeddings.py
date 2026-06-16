"""
Q2: 生成季度级Kronos Embeddings
为每个季度窗口（63根日K）生成Kronos context embeddings
"""

import pandas as pd
import numpy as np
import os
import sys
sys.path.append('Kronos')

from model import Kronos, KronosTokenizer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib
from tqdm import tqdm
import torch

def load_kronos():
    """加载Kronos-base模型"""
    print("\n" + "="*80)
    print("加载Kronos-base模型 (102.3M参数)")
    print("="*80)

    try:
        print("\n正在加载tokenizer...")
        tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")

        print("正在加载模型...")
        model = Kronos.from_pretrained("NeoQuasar/Kronos-base")

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        tokenizer = tokenizer.to(device)
        model = model.to(device)
        tokenizer.eval()
        model.eval()

        print(f"\n模型加载成功！")
        print(f"  设备: {device}")
        print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")

        return tokenizer, model, device

    except Exception as e:
        print(f"\n错误: {e}")
        return None, None, None

def normalize_kline_data(df_window):
    """归一化K线数据"""
    ohlcv_cols = ['open', 'high', 'low', 'close', 'volume']

    if 'amount' in df_window.columns:
        cols = ohlcv_cols + ['amount']
    else:
        cols = ohlcv_cols

    data = df_window[cols].values
    scaler = MinMaxScaler(feature_range=(-5, 5))
    data_norm = scaler.fit_transform(data)

    return data_norm

def generate_embedding_for_window(tokenizer, model, device, df_window):
    """
    为单个季度窗口生成embedding
    使用context representation（改进版）
    """
    data_norm = normalize_kline_data(df_window)
    x = torch.FloatTensor(data_norm).unsqueeze(0).to(device)

    with torch.no_grad():
        token_ids = tokenizer.encode(x, half=True)
        seq_len = token_ids[0].size(1)
        time_stamp = torch.zeros(1, seq_len, 5).to(device)

        s1_logits, context = model.decode_s1(token_ids[0], token_ids[1], time_stamp)
        embedding = context.mean(dim=1).squeeze(0).cpu().numpy()

    return embedding

def generate_quarterly_embeddings():
    """为所有季度窗口生成embeddings"""
    print("\n" + "="*80)
    print("Q2: 生成季度级Kronos Embeddings")
    print("="*80)

    # 加载模型
    tokenizer, model, device = load_kronos()
    if model is None:
        print("\n无法加载模型，退出")
        return None

    # 加载数据
    print("\n加载数据...")
    df_kline = pd.read_parquet('kline_daily.parquet')
    df_windows = pd.read_csv('quarterly_windows_index.csv')

    print(f"K线数据: {len(df_kline)}行")
    print(f"季度窗口数: {len(df_windows)}")

    # 生成embeddings
    print("\n生成embeddings...")
    embeddings_list = []
    failed_count = 0

    for idx, row in tqdm(df_windows.iterrows(), total=len(df_windows), desc="处理季度窗口"):
        ts_code = row['ts_code']
        year = row['year']
        quarter = row['quarter']
        start_date = str(row['start_date'])
        end_date = str(row['actual_end_date'])

        # 获取该窗口的K线数据
        df_window = df_kline[
            (df_kline['ts_code'] == ts_code) &
            (df_kline['date'] >= start_date) &
            (df_kline['date'] <= end_date)
        ].copy()

        df_window = df_window.sort_values('date')

        if len(df_window) < 10:
            failed_count += 1
            continue

        try:
            embedding = generate_embedding_for_window(tokenizer, model, device, df_window)

            emb_dict = {
                'ts_code': ts_code,
                'year': year,
                'quarter': quarter
            }

            for i, val in enumerate(embedding):
                emb_dict[f'emb_{i}'] = val

            embeddings_list.append(emb_dict)

        except Exception as e:
            print(f"\n错误: {ts_code}_{year}Q{quarter} 失败: {e}")
            failed_count += 1
            continue

    df_embeddings = pd.DataFrame(embeddings_list)

    print(f"\n成功生成 {len(df_embeddings)} 个embeddings，失败 {failed_count} 个")

    if len(df_embeddings) == 0:
        print("\n错误: 没有成功生成任何embeddings")
        return None

    # 保存原始embeddings
    os.makedirs('embeddings', exist_ok=True)
    df_embeddings.to_parquet('embeddings/quarterly_kronos_raw.parquet', index=False)

    print(f"\n原始embeddings已保存")
    print(f"  形状: {df_embeddings.shape}")
    print(f"  Embedding维度: {len([c for c in df_embeddings.columns if c.startswith('emb_')])}")

    # PCA降维到16维（季度数据更多，可以用更少维度）
    print("\nPCA降维到16维...")
    emb_cols = [c for c in df_embeddings.columns if c.startswith('emb_')]
    X_emb = df_embeddings[emb_cols].values

    scaler = StandardScaler()
    X_emb_scaled = scaler.fit_transform(X_emb)

    pca = PCA(n_components=16, random_state=42)
    X_emb_pca = pca.fit_transform(X_emb_scaled)

    print(f"  解释方差比: {pca.explained_variance_ratio_.sum():.4f}")
    print(f"  前5个主成分: {pca.explained_variance_ratio_[:5]}")

    # 创建PCA DataFrame
    df_pca = df_embeddings[['ts_code', 'year', 'quarter']].copy()
    for i in range(16):
        df_pca[f'kronos_{i}'] = X_emb_pca[:, i]

    # 保存
    df_pca.to_parquet('embeddings/quarterly_kronos_pca16.parquet', index=False)

    joblib.dump({
        'scaler': scaler,
        'pca': pca
    }, 'embeddings/quarterly_kronos_pca16_transform.pkl')

    print(f"\nPCA embeddings已保存")
    print(f"  形状: {df_pca.shape}")

    print("\n" + "="*80)
    print("Q2 完成！")
    print("="*80)
    print("\n生成的文件:")
    print("  1. embeddings/quarterly_kronos_raw.parquet")
    print("  2. embeddings/quarterly_kronos_pca16.parquet")
    print("  3. embeddings/quarterly_kronos_pca16_transform.pkl")

    return df_pca

if __name__ == '__main__':
    os.chdir(r'D:\vscodeprojects\zhedalunwen0107\kronos_integration')
    generate_quarterly_embeddings()
