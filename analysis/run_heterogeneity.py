# -*- coding: utf-8 -*-
"""描述性统计 + 相关性矩阵 + 异质性分组回归(按规模/研发强度/盈利状态)。
数据已标准化,被解释变量为标准化企业价值,N=1879。输出 thesis_hetero_numbers.json"""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
import statsmodels.api as sm
df=pd.read_csv('merged_biotech_dataset_with_indicators.csv')
df['end_date']=df['end_date'].astype(str); df['year']=df['end_date'].str[:4].astype(int)
df=df[(df['year']>=2018)&(df['year']<=2022)].copy()
G={'rd_expense':'研发投入','rd_to_revenue':'研发强度','netprofit_margin':'销售净利率','eps':'每股收益EPS',
 'revenue_growth':'营业收入增长率','debt_to_assets':'资产负债率','quick_ratio':'速动比率','receivable_turnover':'应收账款周转率',
 'ann_profit_score':'年报盈利评分','ann_growth_score':'年报成长评分','ann_risk_score':'年报风险评分',
 'ann_innovation_score':'年报创新评分','ann_management_score':'年报管理评分','total_assets':'总资产'}
fund=['rd_expense','rd_to_revenue','netprofit_margin','eps','revenue_growth','debt_to_assets','quick_ratio','receivable_turnover']
text=['ann_innovation_score','ann_profit_score','ann_growth_score','ann_risk_score','ann_management_score']
for c in fund+['total_assets']: df[c]=df[c].fillna(df[c].median())
for c in text: df[c]=df[c].fillna(0)
Y='total_market_value'; df=df.dropna(subset=[Y])
RES={'n':int(len(df))}

# 1. 描述性统计(标准化数据)
desc=[]
for c in fund+text+[Y]:
    s=df[c]; desc.append({'var':G.get(c,'企业价值' if c==Y else c),
      'mean':round(float(s.mean()),3),'std':round(float(s.std()),3),
      'min':round(float(s.min()),3),'p50':round(float(s.median()),3),'max':round(float(s.max()),3)})
RES['descriptive']=desc

# 2. 相关性矩阵(核心变量)
core=[Y,'rd_expense','netprofit_margin','revenue_growth','debt_to_assets','quick_ratio','ann_profit_score']
cm=df[core].corr().round(3).values.tolist()
RES['corr']={'labels':['企业价值','研发投入','销售净利率','营收增长率','资产负债率','速动比率','年报盈利评分'],'m':cm}

# 3. 异质性分组回归
def z(d,cols): X=d[cols].copy(); return (X-X.mean())/X.std()
def reg(d,cols):
    yr=pd.get_dummies(d['year'],prefix='yr',drop_first=True).astype(float)
    X=sm.add_constant(pd.concat([z(d,cols).reset_index(drop=True),yr.reset_index(drop=True)],axis=1))
    m=sm.OLS(d[Y].values,X.values).fit(cov_type='HC1')
    names=['const']+cols+list(yr.columns); out={}
    for n,b,t,p in zip(names,m.params,m.tvalues,m.pvalues):
        if n in('rd_expense','netprofit_margin','ann_profit_score'):
            out[G[n]]={'beta':round(float(b),3),'t':round(float(t),2),
                       'sig':'***' if p<0.01 else '**' if p<0.05 else '*' if p<0.1 else ''}
    return {'n':int(m.nobs),'adjR2':round(float(m.rsquared_adj),3),'coef':out}
cols2=fund+text
splits={}
# 规模
med=df['total_assets'].median()
splits['规模大']=reg(df[df['total_assets']>=med],cols2); splits['规模小']=reg(df[df['total_assets']<med],cols2)
# 研发强度
med=df['rd_to_revenue'].median()
splits['研发强度高']=reg(df[df['rd_to_revenue']>=med],cols2); splits['研发强度低']=reg(df[df['rd_to_revenue']<med],cols2)
# 盈利状态
med=df['netprofit_margin'].median()
splits['高盈利']=reg(df[df['netprofit_margin']>=med],cols2); splits['低盈利']=reg(df[df['netprofit_margin']<med],cols2)
RES['hetero']=splits
for k,v in splits.items():
    print(f"{k:8s} N={v['n']:4d} adjR2={v['adjR2']:.3f}  研发投入β={v['coef'].get('研发投入',{}).get('beta')}{v['coef'].get('研发投入',{}).get('sig','')}")
json.dump(RES,open('paper/thesis_hetero_numbers.json','w',encoding='utf-8'),ensure_ascii=False,indent=2)
print('\n相关性(企业价值与研发投入):',RES['corr']['m'][0][1])
print('已写入 paper/thesis_hetero_numbers.json  N=',RES['n'])
