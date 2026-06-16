# -*- coding: utf-8 -*-
"""模型比较: 线性回归 vs 前馈神经网络 vs XGBoost (季度完整融合数据,同口径) + 片仔癀案例"""
import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings('ignore')
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
df=pd.read_csv('merged_biotech_dataset_with_indicators.csv')
df['end_date']=df['end_date'].astype(str); df['year']=df['end_date'].str[:4].astype(int)
df['month']=df['end_date'].str[4:6].astype(int)
df['quarter']=df['month'].map({3:1,6:2,9:3,12:4,1:1,2:1,4:2,5:2,7:3,8:3,10:4,11:4})
df=df[(df['year']>=2018)&(df['year']<=2022)].copy()
fin=['roe','roa','eps','gross_margin','netprofit_margin','revenue_growth','assets_growth','receivable_turnover','quick_ratio','debt_to_assets','rd_expense','rd_to_revenue','pe_ratio','pb_ratio','ps_ratio','avg_turnover_rate','price_volatility','dividend_yield']
cols=df.columns.tolist(); ann=cols.index('ann_innovation_score'); ds=cols[ann:]
emb=pd.read_parquet('kronos_integration/embeddings/quarterly_kronos_pca16.parquet')
kron=[c for c in emb.columns if c.startswith('kronos_')]
dm=df.merge(emb,on=['ts_code','year','quarter'],how='inner')
full=fin+ds+kron
for c in full:
    if c in dm and dm[c].isnull().any(): dm[c]=dm[c].fillna(dm[c].median())
dm[full]=dm[full].fillna(0)
X=dm[full].values.astype(float); y=dm['total_market_value'].values.astype(float)
sx=MinMaxScaler().fit(X); sy=MinMaxScaler().fit(y.reshape(-1,1))
Xn=sx.transform(X); yn=sy.transform(y.reshape(-1,1)).flatten()
Xtr,Xte,ytr,yte=train_test_split(Xn,yn,test_size=0.3,random_state=42)
def mse(model):
    model.fit(Xtr,ytr); p=model.predict(Xte); return float(np.mean((yte-p)**2))
res={}
res['线性回归']=mse(LinearRegression())
res['前馈神经网络']=mse(MLPRegressor(hidden_layer_sizes=(32,16),activation='tanh',max_iter=1000,random_state=42))
res['XGBoost']=mse(XGBRegressor(n_estimators=100,max_depth=6,learning_rate=0.1,random_state=42,n_jobs=-1))
print('=== 模型比较(季度完整融合,测试集MSE) ===')
for k,v in res.items(): print(f'  {k}: {v:.6f}')

# 片仔癀案例(在原始df,可能无embedding,故用df而非dm)
pz=df[df['name']=='片仔癀']
print('\n片仔癀: 行数(df)=',len(pz),' 行数(dm)=',len(dm[dm['name']=='片仔癀']))
if len(pz):
    drv={'rd_expense':'研发投入','rd_to_revenue':'研发强度','netprofit_margin':'销售净利率','revenue_growth':'营收增长率','ann_profit_score':'年报盈利评分','ann_innovation_score':'年报创新评分'}
    prof={drv[c]:round(float(pz[c].mean()),2) for c in drv if c in pz}
    rk=int(df.groupby('name')['total_market_value'].mean().rank(ascending=False)['片仔癀'])
    print('  实际价值=%.2f 排名=%d/95'%(pz['total_market_value'].mean(),rk))
    print('  画像:',prof)
    res['_pianzaihuang']={'value':round(float(pz['total_market_value'].mean()),2),'rank':rk,'profile':prof}
json.dump(res,open('paper/thesis_modelcompare.json','w',encoding='utf-8'),ensure_ascii=False,indent=2)
print('已写入')
