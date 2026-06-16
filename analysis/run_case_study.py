# -*- coding: utf-8 -*-
"""典型企业案例分析数据: 训练完整融合模型, 对案例企业输出 模型估值vs实际 + 价值驱动画像。
数据为标准化值, 估值为标准化企业价值。"""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

df = pd.read_csv('merged_biotech_dataset_with_indicators.csv')
df['end_date'] = df['end_date'].astype(str); df['year'] = df['end_date'].str[:4].astype(int)
df['month'] = df['end_date'].str[4:6].astype(int)
df['quarter'] = df['month'].map({3:1,6:2,9:3,12:4,1:1,2:1,4:2,5:2,7:3,8:3,10:4,11:4})
df = df[(df['year'] >= 2018) & (df['year'] <= 2022)].copy()
fin = ['roe','roa','eps','gross_margin','netprofit_margin','revenue_growth','assets_growth',
       'receivable_turnover','quick_ratio','debt_to_assets','rd_expense','rd_to_revenue',
       'pe_ratio','pb_ratio','ps_ratio','avg_turnover_rate','price_volatility','dividend_yield']
cols = df.columns.tolist(); ann = cols.index('ann_innovation_score'); dsblock = cols[ann:]
emb = pd.read_parquet('kronos_integration/embeddings/quarterly_kronos_pca16.parquet')
kron = [c for c in emb.columns if c.startswith('kronos_')]
dm = df.merge(emb, on=['ts_code','year','quarter'], how='inner')
full = fin + dsblock + kron
for c in full:
    if c in dm and dm[c].isnull().any(): dm[c] = dm[c].fillna(dm[c].median())
dm[full] = dm[full].fillna(0)
X = dm[full].values.astype(float); y = dm['total_market_value'].values.astype(float)
sx = MinMaxScaler().fit(X); sy = MinMaxScaler().fit(y.reshape(-1,1))
Xn = sx.transform(X); yn = sy.transform(y.reshape(-1,1)).flatten()
itr, ite = train_test_split(np.arange(len(dm)), test_size=0.3, random_state=42)
m = XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1)
m.fit(Xn[itr], yn[itr])
dm['pred_norm'] = sy.inverse_transform(m.predict(Xn).reshape(-1,1)).flatten()

cases = {'恒瑞医药':'创新药龙头','泰格医药':'CXO(临床CRO)','片仔癀':'中药/品牌','复星医药':'综合创新'}
drivers = {'rd_expense':'研发投入','rd_to_revenue':'研发强度','netprofit_margin':'销售净利率',
           'revenue_growth':'营收增长率','quick_ratio':'速动比率','ann_profit_score':'年报盈利评分',
           'ann_innovation_score':'年报创新评分'}
rankser = dm.groupby('name')['total_market_value'].mean().rank(ascending=False)
RES = {}
for nm, desc in cases.items():
    sub = dm[dm['name'] == nm]
    if len(sub) == 0: continue
    prof = {drivers[c]: round(float(sub[c].mean()), 2) for c in drivers if c in sub}
    RES[nm] = {'desc': desc, 'n': int(len(sub)),
               'value_actual': round(float(sub['total_market_value'].mean()), 2),
               'value_pred': round(float(sub['pred_norm'].mean()), 2),
               'rank_value': int(rankser[nm]), 'profile': prof}
    print(nm, desc, 'n=%d 实际=%.2f 估值=%.2f 排名=%d' % (
        len(sub), RES[nm]['value_actual'], RES[nm]['value_pred'], RES[nm]['rank_value']))
    print('   ', prof)
RES['_note'] = '标准化企业价值; 完整融合XGBoost(96维); 价值排名为95家中按平均标准化价值降序'
json.dump(RES, open('paper/thesis_case_numbers.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
print('已写入 paper/thesis_case_numbers.json')
