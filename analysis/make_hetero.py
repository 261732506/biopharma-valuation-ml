import pandas as pd, numpy as np, warnings, json
warnings.filterwarnings('ignore')
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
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
dm=df.merge(emb,on=['ts_code','year','quarter'],how='inner').reset_index(drop=True)
feats=fin+ds+kron
d=dm.copy()
for c in feats:
    if d[c].isnull().any(): d[c]=d[c].fillna(d[c].median())
d[feats]=d[feats].fillna(0)
X=d[feats].values.astype(float); y=d['total_market_value'].values.astype(float)
mv=d['total_market_value'].values.astype(float)
rd=d['rd_to_revenue'].values.astype(float)
sx=MinMaxScaler().fit(X); sy=MinMaxScaler().fit(y.reshape(-1,1))
Xn=sx.transform(X); yn=sy.transform(y.reshape(-1,1)).flatten()
idx=np.arange(len(d)); itr,ite=train_test_split(idx,test_size=0.3,random_state=42)
m=XGBRegressor(n_estimators=100,max_depth=6,learning_rate=0.1,random_state=42,n_jobs=-1)
m.fit(Xn[itr],yn[itr]); pred=m.predict(Xn[ite])
se=(yn[ite]-pred)**2
mv_te=mv[ite]; rd_te=rd[ite]
def terciles(vals, names):
    q1,q2=np.percentile(vals,[33.33,66.67])
    g=np.where(vals<q1,0,np.where(vals<q2,1,2))
    out=[]
    for k in range(3):
        msk=g==k
        out.append({'group':names[k],'n':int(msk.sum()),'mse':float(se[msk].mean()),
                    'range':f'[{vals[msk].min():.2f}, {vals[msk].max():.2f}]'})
    return out
res={'overall_test_mse':float(se.mean()),'n_test':int(len(ite)),
     'by_market_cap':terciles(mv_te,['小市值','中市值','大市值']),
     'by_rd_intensity':terciles(rd_te,['低研发','中研发','高研发'])}
print(json.dumps(res,ensure_ascii=False,indent=2))
json.dump(res,open('paper/thesis_hetero.json','w',encoding='utf-8'),ensure_ascii=False,indent=2)
