"""
Q1: 准备季度级K线窗口
为每个股票的每个季度末生成63根日K线窗口（约3个月交易日）
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def prepare_quarterly_kline_windows():
    """
    为每个季度末准备K线窗口
    """
    print("\n" + "="*80)
    print("Q1: 准备季度级K线窗口")
    print("="*80)

    # 加载K线数据
    print("\n加载K线数据...")
    df_kline = pd.read_parquet('kline_daily.parquet')

    print(f"K线数据: {len(df_kline)}行")
    print(f"股票数: {df_kline['ts_code'].nunique()}")
    print(f"日期范围: {df_kline['date'].min()} - {df_kline['date'].max()}")

    # 定义季度末日期
    quarters = []
    for year in [2018, 2019, 2020, 2021, 2022]:
        for q in [1, 2, 3, 4]:
            if q == 1:
                quarter_end = f"{year}0331"
            elif q == 2:
                quarter_end = f"{year}0630"
            elif q == 3:
                quarter_end = f"{year}0930"
            else:
                quarter_end = f"{year}1231"
            quarters.append({
                'year': year,
                'quarter': q,
                'quarter_end': quarter_end
            })

    print(f"\n季度数: {len(quarters)}")

    # 为每个股票的每个季度创建窗口
    print("\n创建季度窗口索引...")
    windows = []
    lookback = 63  # 约3个月交易日

    stocks = df_kline['ts_code'].unique()

    for ts_code in stocks:
        df_stock = df_kline[df_kline['ts_code'] == ts_code].copy()
        df_stock = df_stock.sort_values('date')

        for q_info in quarters:
            quarter_end = q_info['quarter_end']

            # 获取该季度末之前的所有数据
            df_quarter = df_stock[df_stock['date'] <= quarter_end]

            if len(df_quarter) == 0:
                continue

            # 获取实际的季度末日期（最接近的交易日）
            actual_end_date = df_quarter['date'].iloc[-1]

            # 获取窗口数据
            if len(df_quarter) >= lookback:
                start_date = df_quarter['date'].iloc[-lookback]
                actual_length = lookback
            else:
                start_date = df_quarter['date'].iloc[0]
                actual_length = len(df_quarter)

            windows.append({
                'ts_code': ts_code,
                'year': q_info['year'],
                'quarter': q_info['quarter'],
                'quarter_end': quarter_end,
                'actual_end_date': actual_end_date,
                'start_date': start_date,
                'window_length': actual_length
            })

    df_windows = pd.DataFrame(windows)

    # 保存窗口索引
    df_windows.to_csv('quarterly_windows_index.csv', index=False, encoding='utf-8-sig')

    print(f"\n季度窗口索引已创建:")
    print(f"  总窗口数: {len(df_windows)}")
    print(f"  平均窗口长度: {df_windows['window_length'].mean():.1f}")
    print(f"  最小窗口长度: {df_windows['window_length'].min()}")
    print(f"  窗口长度>=63的比例: {(df_windows['window_length'] >= 63).sum() / len(df_windows) * 100:.1f}%")

    # 按年份和季度统计
    print(f"\n按年份季度统计:")
    stats = df_windows.groupby(['year', 'quarter']).size().reset_index(name='count')
    for _, row in stats.iterrows():
        print(f"  {row['year']}Q{row['quarter']}: {row['count']}个窗口")

    print(f"\n文件已保存: quarterly_windows_index.csv")

    return df_windows

if __name__ == '__main__':
    os.chdir(r'D:\vscodeprojects\zhedalunwen0107\kronos_integration')
    prepare_quarterly_kline_windows()
