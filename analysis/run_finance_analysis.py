# -*- coding: utf-8 -*-
"""金融实证分析: 描述性统计 + 价值相关性回归 + 共线性 + 相关矩阵。
输出 paper/thesis_finance_numbers.json, 供第5章引用。所有数字真实可复现。"""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

df = pd.read_csv('merged_biotech_dataset_with_indicators.csv')
df['end_date']=df['end_date'].astype(str)
df['year']=df['end_date'].str[:4].astype(int)
df=df[(df['year']>=2018)&(df['year']<=2022)].copy()
df=df[df['total_market_value']>0].copy()
df['lnMV']=np.log(df['total_market_value'])

# 变量分组(中文标签用于正文表)
groups = {
 'roe':'净资产收益率ROE','roa':'总资产收益率ROA','netprofit_margin':'销售净利率','eps':'每股收益EPS','gross_margin':'毛利率',
 'revenue_growth':'营业收入增长率','assets_growth':'总资产增长率',
 'quick_ratio':'速动比率','debt_to_assets':'资产负债率','receivable_turnover':'应收账款周转率',
 'rd_expense':'研发投入','rd_to_revenue':'研发强度',
 'avg_turnover_rate':'换手率','price_volatility':'股价波动率','dividend_yield':'股息率',
 'ann_innovation_score':'年报创新评分','ann_profit_score':'年报盈利评分','ann_growth_score':'年报成长评分',
 'ann_risk_score':'年报风险评分','ann_management_score':'年报管理评分'}
fund=['roe','roa','netprofit_margin','eps','gross_margin','revenue_growth','assets_growth',
      'quick_ratio','debt_to_assets','receivable_turnover','rd_expense','rd_to_revenue']
text=['ann_innovation_score','ann_profit_score','ann_growth_score','ann_risk_score','ann_management_score']
mkt=['avg_turnover_rate','price_volatility','dividend_yield']
allv=fund+mkt+text
for c in fund+mkt: df[c]=df[c].fillna(df[c].median())
for c in text: df[c]=df[c].fillna(0)

RES={}
# 1. 描述性统计
desc={}
desc['lnMV']={'label':'企业价值(市值对数)','mean':float(df['lnMV'].mean()),'std':float(df['lnMV'].std()),
              'min':float(df['lnMV'].min()),'median':float(df['lnMV'].median()),'max':float(df['lnMV'].max())}
for c in allv:
    desc[c]={'label':groups[c],'mean':float(df[c].mean()),'std':float(df[c].std()),
             'min':float(df[c].min()),'median':float(df[c].median()),'max':float(df[c].max())}
RES['n_obs']=int(len(df)); RES['descriptive']=desc
print(f"N={len(df)}  描述性统计变量数={len(desc)}")

# 2. 标准化回归 (betas可比) + 年度FE + 稳健SE
def z(cols):
    X=df[cols].copy(); return (X-X.mean())/X.std()
yr=pd.get_dummies(df['year'],prefix='yr',drop_first=True).astype(float)
def fit(cols,label):
    X=pd.concat([z(cols),yr],axis=1); X=sm.add_constant(X)
    m=sm.OLS(df['lnMV'].values,X.values).fit(cov_type='HC1')
    names=['const']+cols+list(yr.columns)
    rows=[]
    for n,b,t,p in zip(names,m.params,m.tvalues,m.pvalues):
        if n=='const' or n.startswith('yr_'): continue
        rows.append({'var':n,'label':groups.get(n,n),'beta':float(b),'t':float(t),'p':float(p),
                     'sig':'***' if p<0.01 else '**' if p<0.05 else '*' if p<0.1 else ''})
    print(f"\n{label}: N={int(m.nobs)} adjR2={m.rsquared_adj:.3f} F={m.fvalue:.1f}")
    for r in rows: print(f"  {r['label']:16s} β={r['beta']:+.3f} t={r['t']:+.2f} {r['sig']}")
    return {'n':int(m.nobs),'adjR2':float(m.rsquared_adj),'R2':float(m.rsquared),
            'F':float(m.fvalue),'rows':rows}
RES['reg_model1_fund']=fit(fund,'模型1 财务基本面')
RES['reg_model2_text']=fit(fund+text,'模型2 +年报文本AI')
RES['reg_model3_all']=fit(fund+mkt+text,'模型3 +市场指标(全)')
RES['delta_adjR2_text']=RES['reg_model2_text']['adjR2']-RES['reg_model1_fund']['adjR2']

# 3. VIF (模型1)
Xv=z(fund); Xv=sm.add_constant(Xv).values
vif=[{'var':groups[c],'vif':float(variance_inflation_factor(Xv,i+1))} for i,c in enumerate(fund)]
RES['vif']=vif
print("\nVIF:", '  '.join(f"{v['var']}={v['vif']:.1f}" for v in vif))

# 4. 相关矩阵(核心变量)
core=['lnMV','rd_expense','netprofit_margin','roe','revenue_growth','debt_to_assets','quick_ratio','ann_profit_score']
corr=df[core].corr().round(3)
RES['corr_core']={'vars':[ 'lnMV' if c=='lnMV' else groups[c] for c in core],
                  'matrix':corr.values.tolist()}

with open('paper/thesis_finance_numbers.json','w',encoding='utf-8') as f:
    json.dump(RES,f,ensure_ascii=False,indent=2)
print("\n已写入 paper/thesis_finance_numbers.json")
