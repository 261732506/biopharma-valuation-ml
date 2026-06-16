# -*- coding: utf-8 -*-
"""价值相关性回归(标准化空间)。注意:季度数据集所有变量已标准化,
故被解释变量直接用 total_market_value(标准化企业价值),不取对数,全样本N=1879,
与机器学习目标/样本完全一致。"""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
df=pd.read_csv('merged_biotech_dataset_with_indicators.csv')
df['end_date']=df['end_date'].astype(str); df['year']=df['end_date'].str[:4].astype(int)
df=df[(df['year']>=2018)&(df['year']<=2022)].copy()
G={'netprofit_margin':'销售净利率','eps':'每股收益EPS','revenue_growth':'营业收入增长率',
 'quick_ratio':'速动比率','debt_to_assets':'资产负债率','receivable_turnover':'应收账款周转率',
 'rd_expense':'研发投入','rd_to_revenue':'研发强度',
 'avg_turnover_rate':'换手率','price_volatility':'股价波动率','dividend_yield':'股息率',
 'ann_innovation_score':'年报创新评分','ann_profit_score':'年报盈利评分','ann_growth_score':'年报成长评分',
 'ann_risk_score':'年报风险评分','ann_management_score':'年报管理评分'}
fund=['rd_expense','rd_to_revenue','netprofit_margin','eps','revenue_growth','debt_to_assets','quick_ratio','receivable_turnover']
text=['ann_innovation_score','ann_profit_score','ann_growth_score','ann_risk_score','ann_management_score']
mkt=['avg_turnover_rate','price_volatility','dividend_yield']
for c in fund+mkt: df[c]=df[c].fillna(df[c].median())
for c in text: df[c]=df[c].fillna(0)
df=df.dropna(subset=['total_market_value'])
Y=df['total_market_value'].values  # 标准化企业价值,不取对数
def z(cols): X=df[cols].copy(); return (X-X.mean())/X.std()
yr=pd.get_dummies(df['year'],prefix='yr',drop_first=True).astype(float)
def fit(cols,label):
    X=sm.add_constant(pd.concat([z(cols),yr],axis=1)); m=sm.OLS(Y,X.values).fit(cov_type='HC1')
    names=['const']+cols+list(yr.columns); rows=[]
    for n,b,t,p in zip(names,m.params,m.tvalues,m.pvalues):
        if n=='const' or n.startswith('yr_'): continue
        rows.append({'label':G.get(n,n),'beta':round(float(b),3),'t':round(float(t),2),
                     'sig':'***' if p<0.01 else '**' if p<0.05 else '*' if p<0.1 else ''})
    print(f"{label}: N={int(m.nobs)} adjR2={m.rsquared_adj:.3f} F={m.fvalue:.1f}")
    for r in rows: print(f"  {r['label']:14s} β={r['beta']:+.3f} t={r['t']:+.2f} {r['sig']}")
    return {'n':int(m.nobs),'adjR2':round(float(m.rsquared_adj),3),'R2':round(float(m.rsquared),3),'F':round(float(m.fvalue),1),'rows':rows}
out={}
out['M1_fund']=fit(fund,'模型1 财务基本面')
out['M2_text']=fit(fund+text,'模型2 +文本AI')
out['M3_all']=fit(fund+mkt+text,'模型3 +市场指标')
out['dR2_text']=round(out['M2_text']['adjR2']-out['M1_fund']['adjR2'],3)
out['dR2_mkt']=round(out['M3_all']['adjR2']-out['M2_text']['adjR2'],3)
Xv=sm.add_constant(z(fund)).values
out['vif']={G[c]:round(float(variance_inflation_factor(Xv,i+1)),2) for i,c in enumerate(fund)}
out['vif_max']=max(out['vif'].values())
out['note']='季度数据集变量已标准化;被解释变量为标准化企业价值(total_market_value),不取对数,N与机器学习一致'
print(f"\nΔadjR2(text)=+{out['dR2_text']}  ΔadjR2(mkt)=+{out['dR2_mkt']}  maxVIF={out['vif_max']}")
fn='paper/thesis_finance_numbers.json'; J=json.load(open(fn,encoding='utf-8')); J['regression_final']=out
# 同时修正描述性统计的说明
J['data_note']='merged季度数据集所有财务/市场/市值变量均已标准化(z-score类),含负值,中位数≈0;真实市值不可从中重建;年度A线数据(X_all18)为原始单位'
json.dump(J,open(fn,'w',encoding='utf-8'),ensure_ascii=False,indent=2); print("已更新",fn)
