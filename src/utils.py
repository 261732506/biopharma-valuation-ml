"""
工具函数模块
提供数据获取、预处理、评估等通用功能
"""

import pandas as pd
import numpy as np
import tushare as ts
import yaml
import time
from datetime import datetime
from scipy.stats.mstats import winsorize
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')


def load_config(config_path='config/config.yaml'):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def init_tushare(token):
    """初始化Tushare接口"""
    ts.set_token(token)
    pro = ts.pro_api()
    return pro


def load_stock_list(file_path):
    """
    读取股票列表
    支持格式：每行一个股票代码（可能带.SH/.SZ后缀）
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    stocks = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # 移除可能的箭头符号
        if '→' in line:
            line = line.split('→')[1]
        stocks.append(line.strip())

    # 过滤空值
    stocks = [s for s in stocks if s]
    print(f"成功读取 {len(stocks)} 只股票")
    return stocks


def get_year_end_trade_date(pro, year):
    """
    获取指定年份的最后一个交易日
    """
    df = pro.trade_cal(
        exchange='SSE',
        start_date=f'{year}1201',
        end_date=f'{year}1231',
        is_open='1'
    )
    if len(df) > 0:
        return df.iloc[-1]['cal_date']
    return f'{year}1231'


def fetch_market_value(pro, ts_code, trade_date):
    """
    获取指定日期的总市值
    """
    try:
        df = pro.daily_basic(
            ts_code=ts_code,
            trade_date=trade_date,
            fields='ts_code,trade_date,total_mv'
        )
        if len(df) > 0:
            return df.iloc[0]['total_mv']
    except Exception as e:
        print(f"获取市值失败 {ts_code} {trade_date}: {e}")
    return np.nan


def fetch_financial_indicators(pro, ts_code, period):
    """
    获取财务指标数据
    period格式: YYYYMMDD (如 20221231)
    """
    try:
        time.sleep(0.3)  # API限流
        df = pro.fina_indicator(
            ts_code=ts_code,
            period=period,
            fields='ts_code,end_date,roa,roe,netprofit_margin,ebit,eps,'
                   'inv_turn,assets_turn,current_ratio,quick_ratio,debt_to_assets,'
                   'assets_yoy,revenue_yoy,rd_exp'
        )
        if len(df) > 0:
            return df.iloc[0]
    except Exception as e:
        print(f"获取财务指标失败 {ts_code} {period}: {e}")
    return None


def fetch_balance_sheet(pro, ts_code, period):
    """获取资产负债表数据"""
    try:
        time.sleep(0.3)
        df = pro.balancesheet(
            ts_code=ts_code,
            period=period,
            fields='ts_code,end_date,total_cur_assets,total_cur_liab,inventories'
        )
        if len(df) > 0:
            return df.iloc[0]
    except Exception as e:
        print(f"获取资产负债表失败 {ts_code} {period}: {e}")
    return None


def fetch_income_statement(pro, ts_code, period):
    """获取利润表数据"""
    try:
        time.sleep(0.3)
        df = pro.income(
            ts_code=ts_code,
            period=period,
            fields='ts_code,end_date,revenue,operate_profit,ebit,ebitda,n_income'
        )
        if len(df) > 0:
            return df.iloc[0]
    except Exception as e:
        print(f"获取利润表失败 {ts_code} {period}: {e}")
    return None


def fetch_top_holders(pro, ts_code, end_date):
    """
    获取前十大股东持股比例
    """
    try:
        time.sleep(0.3)
        # 获取前十大股东
        df = pro.top10_holders(
            ts_code=ts_code,
            end_date=end_date
        )

        if len(df) > 0:
            # 计算第一大、前五大、前十大股东持股比例
            top1 = df.iloc[0]['hold_ratio'] if len(df) >= 1 else np.nan
            top5 = df.iloc[:5]['hold_ratio'].sum() if len(df) >= 5 else np.nan
            top10 = df['hold_ratio'].sum()

            return {
                'top1_ratio': top1,
                'top5_ratio': top5,
                'top10_ratio': top10
            }
    except Exception as e:
        print(f"获取股东数据失败 {ts_code} {end_date}: {e}")

    return {
        'top1_ratio': np.nan,
        'top5_ratio': np.nan,
        'top10_ratio': np.nan
    }


def fetch_institutional_holders(pro, ts_code, end_date):
    """
    获取机构投资者持股比例
    """
    try:
        time.sleep(0.3)
        df = pro.stk_holdertrade(
            ts_code=ts_code,
            end_date=end_date
        )

        if len(df) > 0:
            # 计算机构持股比例（这里简化处理）
            return df['hold_ratio'].sum()
    except Exception as e:
        pass

    return np.nan


def check_st_status(pro, ts_code, trade_date):
    """
    检查股票是否为ST
    """
    try:
        df = pro.namechange(ts_code=ts_code)
        if len(df) > 0:
            for _, row in df.iterrows():
                if 'ST' in row['name'] or '*ST' in row['name']:
                    # 检查日期范围
                    if row['start_date'] <= trade_date <= (row['end_date'] if pd.notna(row['end_date']) else '99991231'):
                        return True
    except:
        pass
    return False


def winsorize_data(data, lower=0.01, upper=0.99):
    """
    Winsorize异常值处理
    """
    if isinstance(data, pd.Series):
        non_na_data = data.dropna()
        if len(non_na_data) == 0:
            return data  # 如果全是NaN，直接返回
        if len(non_na_data) < 3:
            return data  # 数据太少，不做处理
        return pd.Series(
            winsorize(non_na_data, limits=[lower, 1-upper]),
            index=non_na_data.index
        )
    elif isinstance(data, pd.DataFrame):
        result = data.copy()
        for col in data.select_dtypes(include=[np.number]).columns:
            result[col] = winsorize_data(data[col], lower, upper)
        return result
    return data


def minmax_normalize(data, feature_range=(0, 1)):
    """
    Min-Max归一化
    """
    scaler = MinMaxScaler(feature_range=feature_range)
    if isinstance(data, pd.DataFrame):
        normalized = scaler.fit_transform(data)
        return pd.DataFrame(normalized, columns=data.columns, index=data.index), scaler
    else:
        normalized = scaler.fit_transform(data.reshape(-1, 1)).flatten()
        return normalized, scaler


def standardize(data):
    """
    标准化（z-score）
    """
    scaler = StandardScaler()
    if isinstance(data, pd.DataFrame):
        standardized = scaler.fit_transform(data)
        return pd.DataFrame(standardized, columns=data.columns, index=data.index), scaler
    else:
        standardized = scaler.fit_transform(data.reshape(-1, 1)).flatten()
        return standardized, scaler


def calculate_metrics(y_true, y_pred):
    """
    计算评估指标：MSE, RMSE, MAE, MAPE
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)

    # MAPE计算（避免除零）
    mask = y_true != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan

    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape
    }


def calculate_metrics_with_r2(y_true, y_pred):
    """
    计算评估指标（包含R²）：MSE, RMSE, MAE, MAPE, R²
    """
    metrics = calculate_metrics(y_true, y_pred)
    metrics['R2'] = r2_score(y_true, y_pred)
    return metrics


def save_metrics(metrics_dict, output_path):
    """
    保存评估指标到CSV
    """
    df = pd.DataFrame(metrics_dict).T
    df.to_csv(output_path)
    print(f"指标已保存到: {output_path}")


def print_metrics(metrics, dataset_name=""):
    """
    打印评估指标
    """
    print(f"\n{'='*50}")
    if dataset_name:
        print(f"{dataset_name} 评估指标:")
    print(f"{'='*50}")
    for key, value in metrics.items():
        if isinstance(value, float):
            if 'MAPE' in key:
                print(f"{key:10s}: {value:>12.2f}%")
            elif 'R2' in key or 'R²' in key:
                print(f"{key:10s}: {value:>12.4f}")
            else:
                print(f"{key:10s}: {value:>12.4e}")
        else:
            print(f"{key:10s}: {value}")
    print(f"{'='*50}\n")


if __name__ == '__main__':
    # 测试配置加载
    config = load_config()
    print("配置加载成功:")
    print(f"  股票列表路径: {config['paths']['stock_list']}")
    print(f"  样本时间: {config['sample']['start_year']}-{config['sample']['end_year']}")
    print(f"  训练比例: {config['split']['train_ratio']}")
