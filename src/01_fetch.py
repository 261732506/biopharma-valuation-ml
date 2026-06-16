"""
步骤1: 数据获取
从Tushare获取95只医药股票2018-2022年的原始数据
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from src.utils import *
import time

# 禁用代理，避免超时
os.environ['NO_PROXY'] = '*'
os.environ['no_proxy'] = '*'
if 'HTTP_PROXY' in os.environ:
    del os.environ['HTTP_PROXY']
if 'HTTPS_PROXY' in os.environ:
    del os.environ['HTTPS_PROXY']
if 'http_proxy' in os.environ:
    del os.environ['http_proxy']
if 'https_proxy' in os.environ:
    del os.environ['https_proxy']


def fetch_all_data(config):
    """
    获取所有股票的原始数据
    """
    # 初始化Tushare
    pro = init_tushare(config['tushare']['token'])

    # 读取股票列表
    stock_list = load_stock_list(config['paths']['stock_list'])
    print(f"\n开始获取 {len(stock_list)} 只股票的数据...")

    # 年份列表
    years = range(config['sample']['start_year'], config['sample']['end_year'] + 1)

    # 存储所有数据
    all_data = []

    for idx, ts_code in enumerate(stock_list, 1):
        print(f"\n[{idx}/{len(stock_list)}] 处理股票: {ts_code}")

        for year in years:
            print(f"  获取 {year} 年数据...", end=' ')

            # 获取年末交易日
            year_end_date = get_year_end_trade_date(pro, year)
            period = f"{year}1231"

            # 检查ST状态
            is_st = check_st_status(pro, ts_code, year_end_date)
            if is_st:
                print(f"跳过（ST股票）")
                continue

            # 初始化数据字典
            data_row = {
                'ts_code': ts_code,
                'year': year,
                'trade_date': year_end_date,
                'period': period
            }

            # 1. 获取市值（目标变量Y）
            market_value = fetch_market_value(pro, ts_code, year_end_date)
            data_row['market_value'] = market_value

            # 2. 获取财务指标
            fina_indicator = fetch_financial_indicators(pro, ts_code, period)
            if fina_indicator is not None:
                data_row['ROA'] = fina_indicator.get('roa', np.nan)
                data_row['ROE'] = fina_indicator.get('roe', np.nan)
                data_row['营业净利率'] = fina_indicator.get('netprofit_margin', np.nan)
                data_row['EPS'] = fina_indicator.get('eps', np.nan)
                data_row['存货周转率'] = fina_indicator.get('inv_turn', np.nan)
                data_row['总资产周转率'] = fina_indicator.get('assets_turn', np.nan)
                data_row['流动比率'] = fina_indicator.get('current_ratio', np.nan)
                data_row['速动比率'] = fina_indicator.get('quick_ratio', np.nan)
                data_row['资产负债率'] = fina_indicator.get('debt_to_assets', np.nan)
                data_row['总资产增长率'] = fina_indicator.get('assets_yoy', np.nan)
                data_row['营业收入增长率'] = fina_indicator.get('revenue_yoy', np.nan)
                data_row['研发支出'] = fina_indicator.get('rd_exp', np.nan)

            # 3. 获取利润表数据（用于计算EBITDA利润率）
            income = fetch_income_statement(pro, ts_code, period)
            if income is not None:
                revenue = income.get('revenue', np.nan)
                ebitda = income.get('ebitda', np.nan)
                if pd.notna(revenue) and pd.notna(ebitda) and revenue != 0:
                    data_row['EBITDA利润率'] = (ebitda / revenue) * 100
                else:
                    data_row['EBITDA利润率'] = np.nan

                # 研发营收比
                if pd.notna(revenue) and pd.notna(data_row.get('研发支出')) and revenue != 0:
                    data_row['研发营收比'] = (data_row['研发支出'] / revenue) * 100
                else:
                    data_row['研发营收比'] = np.nan

            # 4. 获取股东数据
            holders = fetch_top_holders(pro, ts_code, period)
            data_row['第一大股东持股比例'] = holders['top1_ratio']
            data_row['前五大股东持股比例'] = holders['top5_ratio']
            data_row['前十大股东持股比例'] = holders['top10_ratio']

            # 5. 获取机构持股比例
            inst_ratio = fetch_institutional_holders(pro, ts_code, period)
            data_row['机构持股比例'] = inst_ratio

            # 6. 研发人数占比（Tushare可能没有，先设为NaN，后续需要补充）
            data_row['研发人数占比'] = np.nan

            all_data.append(data_row)
            print("完成")

            # 控制请求频率
            time.sleep(0.2)

    # 转换为DataFrame
    df = pd.DataFrame(all_data)

    # 保存原始数据
    output_path = os.path.join(config['paths']['data_dir'], 'raw', 'raw_data.csv')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8-sig')

    print(f"\n{'='*60}")
    print(f"数据获取完成！")
    print(f"总样本数: {len(df)}")
    print(f"保存路径: {output_path}")
    print(f"{'='*60}")

    # 显示数据概览
    print("\n数据概览:")
    print(df.head())
    print("\n数据信息:")
    print(df.info())
    print("\n缺失值统计:")
    print(df.isnull().sum())

    return df


if __name__ == '__main__':
    # 加载配置
    config = load_config('config/config.yaml')

    # 获取数据
    df = fetch_all_data(config)

    print("\n数据获取脚本执行完成！")
