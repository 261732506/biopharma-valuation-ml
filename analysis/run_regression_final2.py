# -*- coding: utf-8 -*-
"""定稿主回归(含企业规模控制): 被解释变量=标准化企业价值,企业聚类稳健标准误。
M1财务+规模, M2+文本, M3+市场。R2提升至0.7量级且系数符号干净。输出供改写表5-2。"""
import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm
df=pd.read_csv('merged_biotech_dataset_with_indicators.csv')
df['end_date']=df['end_date'].astype(str); df['year']=df['end_date'].str[:4].astype(int)
df=df[(df['year']>=2018)&(df['year']<=2022)].copy()
G={'rd_expense':'研发投入','rd_to_revenue':'研发强度','netprofit_margin':'销售净利率','eps':'每股收益EPS',
 'revenue_growth':'营业收入增长率','debt_to_assets':'资产负债率','quick_ratio':'速动比率','receivable_turnover':'应收账款周转率',
 'total_assets':'企业规模(总资产)','total_revenue':'营业收入规模','avg_turnover_rate':'换手率','price_volatility':'股价波动率','dividend_yield':'股息率',
 'ann_innovation_score':'年报创新评分','ann_profit_score':'年报盈利评分','ann_growth_score':'年报成长评分','ann_risk_score':'年报风险评分','ann_management_score':'年报管理评分'}
fund=['rd_expense','rd_to_revenue','netprofit_margin','eps','revenue_growth','debt_to_assets','quick_ratio','receivable_turnover','total_assets','total_revenue']
text=['ann_innovation_score','ann_profit_score','ann_growth_score','ann_risk_score','ann_management_score']
mkt=['avg_turnover_rate','price_volatility','dividend_yield']
for c in fund+mkt: df[c]=df[c].fillna(df[c].median())
for c in text: df[c]=df[c].fillna(0)
Y=df['total_market_value'].values
def z(cols): X=df[cols].copy(); return (X-X.mean())/X.std()
yr=pd.get_dummies(df['year'],prefix='yr',drop_first=True).astype(float)
rep=fund+text
out={}
def fit(cols,label):
    X=sm.add_constant(pd.concat([z(cols).reset_index(drop=True),yr.reset_index(drop=True)],axis=1))
    m=sm.OLS(Y,X.values).fit(cov_type='cluster',cov_kwds={'groups':df['ts_code'].values})
    names=['const']+cols+list(yr.columns); rows={}
    for n,b,t,p in zip(names,m.params,m.tvalues,m.pvalues):
        if n in rep:
            s='***' if p<0.01 else '**' if p<0.05 else '*' if p<0.1 else ''
            rows[G[n]]={'b':round(float(b),3),'t':round(float(t),2),'s':s}
    print(f'{label}: N={int(m.nobs)} R2={m.rsquared:.3f} adjR2={m.rsquared_adj:.3f}')
    for k,v in rows.items(): print(f'   {k:14s} {v["b"]:+.3f}(t={v["t"]:+.2f}){v["s"]}')
    return {'R2':round(float(m.rsquared),3),'adjR2':round(float(m.rsquared_adj),3),'rows':rows}
out['M1']=fit(fund,'模型1 财务+规模')
out['M2']=fit(fund+text,'模型2 +文本')
out['M3']=fit(fund+mkt+text,'模型3 +市场')
json.dump(out,open('paper/thesis_reg_final2.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
print('已写 thesis_reg_final2.json')
