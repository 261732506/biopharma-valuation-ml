"""
M2: 生成Kronos Embeddings (使用官方API)
模型: Kronos-base (102.3M参数)
策略: Mean pooling + PCA-32
"""

import pandas as pd
import numpy as np
import os
import sys
sys.path.append('Kronos')

from model import Kronos, KronosTokenizer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import joblib
from tqdm import tqdm
import torch

def load_kronos():
    """
    加载Kronos-base模型和tokenizer
    """
    print("\n" + "="*80)
    print("加载Kronos-base模型 (102.3M参数)")
    print("="*80)

    try:
        print("\n正在加载tokenizer...")
        tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")

        print("正在加载模型...")
        model = Kronos.from_pretrained("NeoQuasar/Kronos-base")

        # 移到GPU
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        model.eval()

        print(f"\n模型加载成功！")
        print(f"  设备: {device}")
        print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")
        print(f"  Max context: 512")

        return tokenizer, model, device

    except Exception as e:
        print(f"\n错误: {e}")
        print("\n请确保:")
        print("  1. 已安装transformers: pip install transformers")
        print("  2. 已安装torch: pip install torch")
        print("  3. 网络可以访问Hugging Face")
        return None, None, None

def generate_embedding_for_window(tokenizer, model, device, df_window):
    """
    为单个窗口生成embedding

    参数:
        tokenizer: Kronos tokenizer
        model: Kronos model
        device: torch device
        df_window: K线窗口数据 (DataFrame with OHLCV columns)

    返回:
        embedding: numpy array
    """
    # 准备OHLCV数据
    ohlcv_cols = ['open', 'high', 'low', 'close', 'volume']

    # 检查是否有amount列
    if 'amount' in df_window.columns:
        data = df_window[ohlcv_cols + ['amount']].values
    else:
        data = df_window[ohlcv_cols].values

    # 转换为DataFrame（Kronos API需要）
    df_input = pd.DataFrame(data, columns=ohlcv_cols + (['amount'] if 'amount' in df_window.columns else []))

    # 使用tokenizer编码
    with torch.no_grad():
        # Tokenize
        tokens = tokenizer.tokenize(df_input)

        # 转换为tensor
        if isinstance(tokens, list):
            tokens = torch.LongTensor(tokens).unsqueeze(0).to(device)  # [1, seq_len]
        else:
            tokens = tokens.to(device)

        # 获取hidden states
        outputs = model(tokens, output_hidden_states=True)

        # 获取最后一层hidden states
        if hasattr(outputs, 'hidden_states'):
            hidden_states = outputs.hidden_states[-1]  # [1, seq_len, hidden_dim]
        elif hasattr(outputs, 'last_hidden_state'):
            hidden_states = outputs.last_hidden_state
        else:
            # 如果没有hidden_states，使用logits
            hidden_states = outputs.logits if hasattr(outputs, 'logits') else outputs[0]

        # Mean pooling
        embedding = hidden_states.mean(dim=1).squeeze(0).cpu().numpy()

    return embedding

def generate_all_embeddings():
    """
    为所有窗口生成embeddings
    """
    print("\n" + "="*80)
    print("M2: 生成Kronos Embeddings")
    print("="*80)

    # 加载模型
    tokenizer, model, device = load_kronos()

    if model is None:
        print("\n无法加载模型，退出")
        return None

    # 加载数据
    print("\n加载数据...")
    df_kline = pd.read_parquet('kline_daily.parquet')
    df_windows = pd.read_csv('windows_index.csv')

    print(f"K线数据: {len(df_kline)}行")
    print(f"窗口数: {len(df_windows)}")

    # 生成embeddings
    print("\n生成embeddings...")
    embeddings_list = []

    for idx, row in tqdm(df_windows.iterrows(), total=len(df_windows), desc="处理窗口"):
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
            print(f"\n警告: {ts_code}_{year} 窗口太短({len(df_window)}根)，跳过")
            continue

        try:
            # 生成embedding
            embedding = generate_embedding_for_window(tokenizer, model, device, df_window)

            # 保存
            emb_dict = {
                'ts_code': ts_code,
                'year': year
            }

            for i, val in enumerate(embedding):
                emb_dict[f'emb_{i}'] = val

            embeddings_list.append(emb_dict)

        except Exception as e:
            print(f"\n错误: {ts_code}_{year} 失败: {e}")
            continue

    # 转换为DataFrame
    df_embeddings = pd.DataFrame(embeddings_list)

    # 保存原始embeddings
    os.makedirs('embeddings', exist_ok=True)
    df_embeddings.to_parquet('embeddings/kronos_emb_base_raw.parquet', index=False)

    print(f"\n原始embeddings已保存")
    print(f"  形状: {df_embeddings.shape}")
    print(f"  Embedding维度: {len([c for c in df_embeddings.columns if c.startswith('emb_')])}")

    # PCA降维
    print("\nPCA降维到32维...")
    emb_cols = [c for c in df_embeddings.columns if c.startswith('emb_')]
    X_emb = df_embeddings[emb_cols].values

    scaler = StandardScaler()
    X_emb_scaled = scaler.fit_transform(X_emb)

    pca = PCA(n_components=32, random_state=42)
    X_emb_pca = pca.fit_transform(X_emb_scaled)

    print(f"  解释方差比: {pca.explained_variance_ratio_.sum():.4f}")
    print(f"  前5个主成分: {pca.explained_variance_ratio_[:5]}")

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
    print(f"  形状: {df_pca.shape}")

    print("\n" + "="*80)
    print("M2 完成！")
    print("="*80)
    print("\n生成的文件:")
    print("  1. embeddings/kronos_emb_base_raw.parquet")
    print("  2. embeddings/kronos_emb_base_pca32.parquet")
    print("  3. embeddings/kronos_emb_base_pca32_transform.pkl")
    print("\n下一步: 运行 M3_train_fusion_model.py")

    return df_pca

if __name__ == '__main__':
    generate_all_embeddings()
