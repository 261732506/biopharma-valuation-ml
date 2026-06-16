"""
M2: 生成Kronos Embeddings
目标: 使用预训练Kronos-small生成价格行为嵌入
策略: Mean pooling + PCA降维到32维
"""

import pandas as pd
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

def load_kronos_model(model_name="NeoQuasar/Kronos-small"):
    """
    加载预训练Kronos模型

    如果本地没有，会自动从Hugging Face下载
    """
    print("\n" + "="*80)
    print("加载Kronos模型")
    print("="*80)

    try:
        print(f"\n模型: {model_name}")
        print("正在加载...")

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)

        # 移到GPU（如果可用）
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        model.eval()

        print(f"✅ 模型加载成功")
        print(f"   设备: {device}")
        print(f"   参数量: {sum(p.numel() for p in model.parameters()):,}")

        return tokenizer, model, device

    except Exception as e:
        print(f"\n❌ 模型加载失败: {e}")
        print("\n请先下载模型:")
        print("  方法1: 使用Hugging Face CLI")
        print("    huggingface-cli download NeoQuasar/Kronos-small")
        print("  方法2: 手动下载")
        print("    https://huggingface.co/NeoQuasar/Kronos-small")
        return None, None, None

def prepare_kline_sequence(df_window):
    """
    准备K线序列，转换为Kronos输入格式

    输入: DataFrame with columns [date, open, high, low, close, volume, amount]
    输出: tensor of shape [seq_len, 5] (OHLCV)
    """
    # 选择OHLCV列
    ohlcv = df_window[['open', 'high', 'low', 'close', 'volume']].values

    # 转换为tensor
    sequence = torch.FloatTensor(ohlcv)

    return sequence

def generate_embedding_for_window(tokenizer, model, device, df_window, pooling='mean'):
    """
    为单个窗口生成embedding

    参数:
        tokenizer: Kronos tokenizer
        model: Kronos model
        device: torch device
        df_window: K线窗口数据
        pooling: 'mean', 'last', 'attention'

    返回:
        embedding: numpy array of shape [hidden_size]
    """
    # 准备输入序列
    sequence = prepare_kline_sequence(df_window)

    # 移到设备
    sequence = sequence.unsqueeze(0).to(device)  # [1, seq_len, 5]

    # 前向传播
    with torch.no_grad():
        # Kronos的输入格式可能需要调整，这里假设直接输入OHLCV
        # 实际使用时需要根据Kronos的API调整
        try:
            outputs = model(sequence)
            hidden_states = outputs.last_hidden_state  # [1, seq_len, hidden_size]
        except:
            # 如果上面的方式不work，尝试tokenizer
            inputs = tokenizer(sequence, return_tensors='pt').to(device)
            outputs = model(**inputs)
            hidden_states = outputs.last_hidden_state

    # Pooling
    if pooling == 'mean':
        embedding = hidden_states.mean(dim=1).squeeze(0)  # [hidden_size]
    elif pooling == 'last':
        embedding = hidden_states[:, -1, :].squeeze(0)  # [hidden_size]
    elif pooling == 'attention':
        # 简单的attention pooling
        attention_weights = torch.softmax(hidden_states.mean(dim=-1), dim=1)  # [1, seq_len]
        embedding = (hidden_states * attention_weights.unsqueeze(-1)).sum(dim=1).squeeze(0)
    else:
        raise ValueError(f"Unknown pooling: {pooling}")

    return embedding.cpu().numpy()

def generate_all_embeddings(tokenizer, model, device,
                           windows_data_path='kline_windows.parquet',
                           pooling='mean',
                           output_path='embeddings/kronos_emb_raw.parquet'):
    """
    为所有窗口生成embeddings
    """
    print("\n" + "="*80)
    print("生成Kronos Embeddings")
    print("="*80)

    # 加载窗口数据
    print(f"\n加载窗口数据: {windows_data_path}")
    df_windows = pd.read_parquet(windows_data_path)

    window_ids = df_windows['window_id'].unique()
    print(f"窗口数量: {len(window_ids)}")
    print(f"Pooling策略: {pooling}")

    # 生成embeddings
    embeddings_list = []

    for window_id in tqdm(window_ids, desc="生成embeddings"):
        # 获取该窗口的K线数据
        df_window = df_windows[df_windows['window_id'] == window_id].copy()
        df_window = df_window.sort_values('date')

        # 提取ts_code和year
        ts_code = df_window['ts_code'].iloc[0]
        year = df_window['year'].iloc[0]

        try:
            # 生成embedding
            embedding = generate_embedding_for_window(
                tokenizer, model, device, df_window, pooling=pooling
            )

            # 保存
            emb_dict = {
                'ts_code': ts_code,
                'year': year,
                'window_id': window_id
            }

            # 添加embedding维度
            for i, val in enumerate(embedding):
                emb_dict[f'emb_{i}'] = val

            embeddings_list.append(emb_dict)

        except Exception as e:
            print(f"\n⚠️  {window_id} 失败: {e}")
            continue

    # 转换为DataFrame
    df_embeddings = pd.DataFrame(embeddings_list)

    # 保存
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_embeddings.to_parquet(output_path, index=False)

    print(f"\n✅ Embeddings已保存: {output_path}")
    print(f"   形状: {df_embeddings.shape}")
    print(f"   Embedding维度: {len([c for c in df_embeddings.columns if c.startswith('emb_')])}")

    return df_embeddings

def apply_pca(df_embeddings, n_components=32,
              output_path='embeddings/kronos_emb_pca32.parquet'):
    """
    对embeddings应用PCA降维
    """
    print("\n" + "="*80)
    print("PCA降维")
    print("="*80)

    # 提取embedding列
    emb_cols = [c for c in df_embeddings.columns if c.startswith('emb_')]
    X_emb = df_embeddings[emb_cols].values

    print(f"\n原始维度: {X_emb.shape[1]}")
    print(f"目标维度: {n_components}")

    # 标准化
    scaler = StandardScaler()
    X_emb_scaled = scaler.fit_transform(X_emb)

    # PCA
    pca = PCA(n_components=n_components, random_state=42)
    X_emb_pca = pca.fit_transform(X_emb_scaled)

    print(f"\n解释方差比: {pca.explained_variance_ratio_.sum():.4f}")
    print(f"前5个主成分: {pca.explained_variance_ratio_[:5]}")

    # 创建新的DataFrame
    df_pca = df_embeddings[['ts_code', 'year', 'window_id']].copy()

    for i in range(n_components):
        df_pca[f'pca_{i}'] = X_emb_pca[:, i]

    # 保存
    df_pca.to_parquet(output_path, index=False)

    print(f"\n✅ PCA embeddings已保存: {output_path}")
    print(f"   形状: {df_pca.shape}")

    # 保存scaler和pca对象（用于后续）
    import joblib
    joblib.dump({
        'scaler': scaler,
        'pca': pca
    }, output_path.replace('.parquet', '_transform.pkl'))

    return df_pca

def main():
    """主函数"""
    print("\n" + "="*80)
    print("M2: 生成Kronos Embeddings")
    print("="*80)
    print("\n目标: 为每个stock-year生成价格行为嵌入")
    print("策略: 预训练Kronos-small + Mean pooling + PCA-32")

    # 检查数据是否准备好
    if not os.path.exists('kline_windows.parquet'):
        print("\n❌ 错误: 未找到kline_windows.parquet")
        print("   请先运行 M1_prepare_kline_data.py")
        return

    # 步骤1: 加载Kronos模型
    tokenizer, model, device = load_kronos_model()

    if model is None:
        print("\n❌ 无法加载模型，退出")
        return

    # 步骤2: 生成原始embeddings
    df_embeddings = generate_all_embeddings(
        tokenizer, model, device,
        pooling='mean',
        output_path='embeddings/kronos_emb_mean_raw.parquet'
    )

    # 步骤3: PCA降维
    df_pca = apply_pca(
        df_embeddings,
        n_components=32,
        output_path='embeddings/kronos_emb_mean_pca32.parquet'
    )

    print("\n" + "="*80)
    print("M2 完成！")
    print("="*80)
    print("\n生成的文件:")
    print("  1. embeddings/kronos_emb_mean_raw.parquet - 原始embeddings")
    print("  2. embeddings/kronos_emb_mean_pca32.parquet - PCA降维后")
    print("  3. embeddings/kronos_emb_mean_pca32_transform.pkl - 转换对象")
    print("\n下一步: 运行 M3_train_fusion_model.py 训练融合模型")

if __name__ == '__main__':
    main()
