"""
M1: K线数据准备
目标: 为每个stock-year生成512根日K窗口
"""

import pandas as pd
import numpy as np
import tushare as ts
import os
from datetime import datetime, timedelta
import time

# 设置Tushare token
ts.set_token('022fe0122b7c9829941beb898d20d5c19db0eb0c62ea8fee51c10000')
pro = ts.pro_api()

def load_stock_list():
    """加载95只股票列表"""
    with open('../unique_stocks.txt', 'r') as f:
        stocks = [line.strip() for line in f if line.strip()]
    return stocks

def fetch_daily_kline(ts_code, start_date='20170101', end_date='20221231'):
    """
    获取单只股票的日频K线数据

    参数:
        ts_code: 股票代码
        start_date: 开始日期（需要比2018早，以保证有足够的历史数据）
        end_date: 结束日期
    """
    try:
        # 获取日线数据
        df = pro.daily(
            ts_code=ts_code,
            start_date=start_date,
            end_date=end_date
        )

        if df is None or len(df) == 0:
            print(f"  {ts_code}: 无数据")
            return None

        # 按日期排序
        df = df.sort_values('trade_date')

        # 重命名列以匹配Kronos格式
        df = df.rename(columns={
            'trade_date': 'date',
            'vol': 'volume'
        })

        # 选择需要的列
        df = df[['ts_code', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount']]

        print(f"  {ts_code}: {len(df)} 根K线")
        return df

    except Exception as e:
        print(f"  {ts_code}: 错误 - {e}")
        return None

def fetch_all_klines(stocks, output_path='kline_daily.parquet'):
    """
    获取所有股票的K线数据
    """
    print("\n" + "="*80)
    print("步骤1: 获取日频K线数据")
    print("="*80)
    print(f"\n股票数量: {len(stocks)}")
    print(f"时间范围: 2017-01-01 至 2022-12-31")
    print(f"目标: 为每个stock-year准备足够的历史数据（512根日K）\n")

    all_data = []

    for i, ts_code in enumerate(stocks, 1):
        print(f"[{i}/{len(stocks)}] 获取 {ts_code}")

        df = fetch_daily_kline(ts_code)
        if df is not None:
            all_data.append(df)

        # API限流
        time.sleep(0.3)

    # 合并所有数据
    if all_data:
        df_all = pd.concat(all_data, ignore_index=True)

        # 保存
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        df_all.to_parquet(output_path, index=False)

        print(f"\n数据已保存: {output_path}")
        print(f"   总行数: {len(df_all)}")
        print(f"   股票数: {df_all['ts_code'].nunique()}")
        print(f"   日期范围: {df_all['date'].min()} - {df_all['date'].max()}")

        return df_all
    else:
        print("\n❌ 未获取到任何数据")
        return None

def create_windows_index(df_kline, years=[2018, 2019, 2020, 2021, 2022],
                        lookback=512, output_path='windows_index.csv'):
    """
    为每个stock-year创建窗口索引

    参数:
        df_kline: K线数据
        years: 需要预测的年份列表
        lookback: 窗口长度（根K线数）
        output_path: 输出路径
    """
    print("\n" + "="*80)
    print("步骤2: 创建窗口索引")
    print("="*80)
    print(f"\n窗口长度: {lookback} 根日K")
    print(f"目标年份: {years}\n")

    windows = []

    stocks = df_kline['ts_code'].unique()

    for ts_code in stocks:
        df_stock = df_kline[df_kline['ts_code'] == ts_code].copy()
        df_stock = df_stock.sort_values('date')

        for year in years:
            # 找到该年最后一个交易日
            year_end = f"{year}1231"
            df_year = df_stock[df_stock['date'] <= year_end]

            if len(df_year) == 0:
                print(f"  {ts_code} {year}: 无数据")
                continue

            # 最后一个交易日
            end_date = df_year['date'].iloc[-1]
            end_idx = df_year.index[-1]

            # 往前数lookback根
            if len(df_year) >= lookback:
                start_idx = df_year.index[-lookback]
                start_date = df_year.loc[start_idx, 'date']
                actual_length = lookback
            else:
                # 不足lookback根，用全部
                start_idx = df_year.index[0]
                start_date = df_year.loc[start_idx, 'date']
                actual_length = len(df_year)

            windows.append({
                'ts_code': ts_code,
                'year': year,
                'start_date': start_date,
                'end_date': end_date,
                'window_length': actual_length,
                'start_idx': start_idx,
                'end_idx': end_idx
            })

    df_windows = pd.DataFrame(windows)

    # 保存
    df_windows.to_csv(output_path, index=False, encoding='utf-8-sig')

    print(f"✅ 窗口索引已保存: {output_path}")
    print(f"   总窗口数: {len(df_windows)}")
    print(f"   平均窗口长度: {df_windows['window_length'].mean():.1f}")
    print(f"   最小窗口长度: {df_windows['window_length'].min()}")
    print(f"   最大窗口长度: {df_windows['window_length'].max()}")

    # 统计不足512根的情况
    insufficient = df_windows[df_windows['window_length'] < lookback]
    if len(insufficient) > 0:
        print(f"\n⚠️  {len(insufficient)} 个窗口不足{lookback}根:")
        print(insufficient[['ts_code', 'year', 'window_length']].to_string(index=False))

    return df_windows

def extract_windows_data(df_kline, df_windows, output_path='kline_windows.parquet'):
    """
    根据窗口索引提取实际的K线数据
    """
    print("\n" + "="*80)
    print("步骤3: 提取窗口数据")
    print("="*80)

    all_windows_data = []

    for idx, row in df_windows.iterrows():
        ts_code = row['ts_code']
        year = row['year']
        start_date = row['start_date']
        end_date = row['end_date']

        # 提取该窗口的K线
        df_window = df_kline[
            (df_kline['ts_code'] == ts_code) &
            (df_kline['date'] >= start_date) &
            (df_kline['date'] <= end_date)
        ].copy()

        df_window = df_window.sort_values('date')

        # 添加窗口标识
        df_window['window_id'] = f"{ts_code}_{year}"
        df_window['year'] = year
        df_window['seq_idx'] = range(len(df_window))

        all_windows_data.append(df_window)

        if (idx + 1) % 50 == 0:
            print(f"  已处理 {idx + 1}/{len(df_windows)} 个窗口")

    # 合并
    df_all_windows = pd.concat(all_windows_data, ignore_index=True)

    # 保存
    df_all_windows.to_parquet(output_path, index=False)

    print(f"\n✅ 窗口数据已保存: {output_path}")
    print(f"   总K线数: {len(df_all_windows)}")
    print(f"   窗口数: {df_all_windows['window_id'].nunique()}")

    return df_all_windows

def main():
    """主函数"""
    print("\n" + "="*80)
    print("M1: K线数据准备")
    print("="*80)
    print("\n目标: 为每个stock-year生成512根日K窗口")
    print("输出:")
    print("  1. kline_daily.parquet - 原始日频K线")
    print("  2. windows_index.csv - 窗口索引")
    print("  3. kline_windows.parquet - 窗口数据")

    # 加载股票列表
    stocks = load_stock_list()
    print(f"\n股票列表: {len(stocks)} 只")

    # 检查是否已有数据
    if os.path.exists('kline_daily.parquet'):
        print("\n发现已有K线数据，跳过下载步骤")
        df_kline = pd.read_parquet('kline_daily.parquet')
    else:
        # 步骤1: 获取K线数据
        df_kline = fetch_all_klines(stocks)
        if df_kline is None:
            print("\n❌ 数据获取失败，退出")
            return

    # 步骤2: 创建窗口索引
    df_windows = create_windows_index(df_kline)

    # 步骤3: 提取窗口数据
    df_all_windows = extract_windows_data(df_kline, df_windows)

    print("\n" + "="*80)
    print("M1 完成！")
    print("="*80)
    print("\n下一步: 运行 M2_generate_embeddings.py 生成Kronos embeddings")

if __name__ == '__main__':
    main()
