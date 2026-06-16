# -*- coding: utf-8 -*-
"""分时段稳健性: 2018-2020 vs 2021-2022 价值相关性回归(模型2)"""
import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm
df=pd.read_csv('merged_biotech_dataset_with_indicators.csv')
df['end_date']=df['end_date'].astype(str); df['year']=df['end_date'].str[:4].astype(int)
df=df[(df['year']>=2018)&(df['year']<=2022)].copy()
G={'rd_expense':'研发投入','rd_to_revenue':'研发强度','netprofit_margin':'销售净利率','eps':'每股收益EPS',
 'revenue_growth':'营业收入增长率','debt_to_assets':'资产负债率','quick_ratio':'速动比率','receivable_turnover':'应收账款周转率',
 'ann_innovation_score':'年报创新评分','ann_profit_score':'年报盈利评分','ann_growth_score':'年报成长评分','ann_risk_score':'年报风险评分','ann_management_score':'年报管理评分'}
fund=['rd_expense','rd_to_revenue','netprofit_margin','eps','revenue_growth','debt_to_assets','quick_ratio','receivable_turnover']
text=['ann_innovation_score','ann_profit_score','ann_growth_score','ann_risk_score','ann_management_score']
for c in fund: df[c]=df[c].fillna(df[c].median())
for c in text: df[c]=df[c].fillna(0)
def reg(d,label):
    cols=fund+text
    X=d[cols].copy(); X=(X-X.mean())/X.std()
    yr=pd.get_dummies(d['year'],prefix='yr',drop_first=True).astype(float)
    Xf=sm.add_constant(pd.concat([X.reset_index(drop=True),yr.reset_index(drop=True)],axis=1))
    m=sm.OLS(d['total_market_value'].values,Xf.values).fit(cov_type='HC1')
    names=['const']+cols+list(yr.columns); out={}
    for n,b,t,p in zip(names,m.params,m.tvalues,m.pvalues):
        if n in('rd_expense','netprofit_margin','revenue_growth','ann_profit_score'):
            out[G[n]]={'beta':round(float(b),3),'t':round(float(t),2),'sig':'***' if p<0.01 else '**' if p<0.05 else '*' if p<0.1 else ''}
    print(f"{label}: N={int(m.nobs)} adjR2={m.rsquared_adj:.3f}")
    for k,v in out.items(): print(f"   {k} β={v['beta']}{v['sig']}")
    return {'n':int(m.nobs),'adjR2':round(float(m.rsquared_adj),3),'coef':out}
res={}
res['early']=reg(df[df['year']<=2020],'2018-2020(早期)')
res['late']=reg(df[df['year']>=2021],'2021-2022(集采常态化后)')
json.dump(res,open('paper/thesis_subperiod.json','w',encoding='utf-8'),ensure_ascii=False,indent=2)
print('已写入')
