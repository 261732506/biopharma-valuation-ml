# -*- coding: utf-8 -*-
"""
论文送审版统一实验脚本 (Single Source of Truth)
=================================================
用当前环境 (xgboost>=3.1) 重跑全部实验, 产出论文正文使用的所有真实数字,
写入 paper/thesis_real_numbers.json。所有数字均可由本脚本复现。

A线: 年度口径复现基准 (data/features/X_all18.csv, 18个原论文指标)
C线: 季度级多模态融合 (财务18 + DeepSeek61 + month季节控制 + Kronos16 = 96维)

评估协议:
- 主口径(对标协议): 全量Min-Max归一化后随机70/30划分, 与对标论文一致(承认含尺度泄漏)
- 稳健口径(无泄漏): 仅训练集拟合scaler / 按时间外推划分(2018-2021训练, 2022测试)
"""
import os, json, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from xgboost import XGBRegressor

ROOT = 'D:/vscodeprojects/zhedalunwen0107'
os.chdir(ROOT)
RES = {}

def metrics(yt, yp):
    mse = float(np.mean((yt - yp) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(yt - yp)))
    m = np.abs(yt) > 1e-10
    mape = float(np.mean(np.abs((yt[m] - yp[m]) / yt[m])) * 100) if m.sum() else float('nan')
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'MAPE': mape}

def xgb():
    return XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1,
                        random_state=42, n_jobs=-1)

# ----------------------------------------------------------------------------
# 数据构建
# ----------------------------------------------------------------------------
def build_quarterly():
    df = pd.read_csv('merged_biotech_dataset_with_indicators.csv')
    df['end_date'] = df['end_date'].astype(str)
    df['year'] = df['end_date'].str[:4].astype(int)
    df['month'] = df['end_date'].str[4:6].astype(int)
    df['quarter'] = df['month'].map({3:1,6:2,9:3,12:4,1:1,2:1,4:2,5:2,7:3,8:3,10:4,11:4})
    df = df[(df['year'] >= 2018) & (df['year'] <= 2022)].copy()
    financial = ['roe','roa','eps','gross_margin','netprofit_margin','revenue_growth',
                 'assets_growth','receivable_turnover','quick_ratio','debt_to_assets',
                 'rd_expense','rd_to_revenue','pe_ratio','pb_ratio','ps_ratio',
                 'avg_turnover_rate','price_volatility','dividend_yield']
    cols = df.columns.tolist()
    ann_idx = cols.index('ann_innovation_score')
    ds_block = cols[ann_idx:]               # 含被误扫入的 month, 共62列
    deepseek61 = [c for c in ds_block if c != 'month']   # 61个真实DeepSeek文本指标
    emb = pd.read_parquet('kronos_integration/embeddings/quarterly_kronos_pca16.parquet')
    kron = [c for c in emb.columns if c.startswith('kronos_')]
    dm = df.merge(emb, on=['ts_code','year','quarter'], how='inner')
    # 主口径特征顺序严格等同 Q4 (财务 + ds_block含month + kronos), 保证复现 0.002135
    full_cols = financial + ds_block + kron
    return dm, financial, deepseek61, kron, full_cols

def prep(d, feats):
    d = d.copy()
    for c in feats:
        if d[c].isnull().any():
            d[c] = d[c].fillna(d[c].median())
    d[feats] = d[feats].fillna(0)
    return d

def run(d, feats, split='random', norm='full', seed=42, year_col='year',
        keep_importance=False):
    d = prep(d, feats)
    X = d[feats].values.astype(float)
    y = d['total_market_value'].values.astype(float)
    if split == 'random':
        idx = np.arange(len(d))
        itr, ite = train_test_split(idx, test_size=0.3, random_state=seed)
    else:  # time: train year<=2021, test year==2022
        yr = d[year_col].values
        itr = np.where(yr <= 2021)[0]
        ite = np.where(yr == 2022)[0]
    if norm == 'full':
        sx = MinMaxScaler().fit(X); sy = MinMaxScaler().fit(y.reshape(-1,1))
    else:  # train-only
        sx = MinMaxScaler().fit(X[itr]); sy = MinMaxScaler().fit(y[itr].reshape(-1,1))
    Xn = sx.transform(X); yn = sy.transform(y.reshape(-1,1)).flatten()
    m = xgb(); m.fit(Xn[itr], yn[itr])
    tr = metrics(yn[itr], m.predict(Xn[itr]))
    te = metrics(yn[ite], m.predict(Xn[ite]))
    out = {'n_train': int(len(itr)), 'n_test': int(len(ite)), 'n_feat': len(feats),
           'train': tr, 'test': te, 'overfit_ratio': tr['MSE'] and te['MSE']/tr['MSE']}
    if keep_importance:
        out['importance'] = sorted(zip(feats, [float(v) for v in m.feature_importances_]),
                                   key=lambda t: -t[1])
        out['_resid'] = (yn[ite] - m.predict(Xn[ite])).tolist()
    return out

# ----------------------------------------------------------------------------
# A线: 年度复现基准
# ----------------------------------------------------------------------------
def build_annual():
    try:
        a = pd.read_csv('data/features/X_all18.csv', encoding='gbk')
    except Exception:
        a = pd.read_csv('data/features/X_all18.csv')
    feat = list(a.columns[4:22])  # 18个特征列 (跳过 ts_code,year,trade_date,period)
    a = a.rename(columns={a.columns[1]: 'year'})
    a['total_market_value'] = a['market_value']
    return a, feat

print('='*70); print('构建数据'); print('='*70)
dm, financial, deepseek61, kron, full_cols = build_quarterly()
annual, afeat = build_annual()
print(f'季度: {len(dm)}样本  财务{len(financial)} DeepSeek{len(deepseek61)} Kronos{len(kron)} month1  全融合{len(full_cols)}维')
print(f'年度: {len(annual)}样本  {len(afeat)}特征')

RES['feature_definition'] = {
    'financial': len(financial), 'deepseek': len(deepseek61), 'month_calendar': 1,
    'kronos': len(kron), 'total_full': len(full_cols),
    'note': 'month为季度日历(季节性)控制变量, 原Q4代码将其与DeepSeek块合并; 此处单列披露',
    'deepseek_empty_dupes': ['patet_granted_weighted','patet_litigation_outcome','equity_cb_framefunding_for_rd']
}

# ----------------------------------------------------------------------------
# 实验1: A线年度基准 (复现 0.004053)
# ----------------------------------------------------------------------------
print('\n[1] A线年度基准');
a_main = run(annual, afeat, 'random', 'full', 42, keep_importance=True)
print(f"  testMSE={a_main['test']['MSE']:.6f} trainMSE={a_main['train']['MSE']:.6e} overfit={a_main['overfit_ratio']:.0f}x")
RES['A_annual_baseline'] = {k:v for k,v in a_main.items() if k != '_resid'}

# ----------------------------------------------------------------------------
# 实验2: C线消融阶梯 (random/full seed42)
# ----------------------------------------------------------------------------
print('\n[2] C线消融阶梯')
ladder = {}
ladder['fin18'] = run(dm, financial, 'random','full',42)
ladder['fin18+kronos16'] = run(dm, financial+kron, 'random','full',42)
ladder['fin18+deepseek'] = run(dm, financial+[c for c in full_cols if c not in financial and not c.startswith('kronos_')], 'random','full',42)
c_full = run(dm, full_cols, 'random','full',42, keep_importance=True)
ladder['fin18+deepseek+kronos(full)'] = {k:v for k,v in c_full.items() if k!='_resid' and k!='importance'}
for k,v in ladder.items():
    print(f"  {k:35s} testMSE={v['test']['MSE']:.6f}")
RES['C_ablation_ladder'] = ladder
RES['C_full'] = {k:v for k,v in c_full.items() if k!='_resid'}

# 改善百分比 (相对A线自建基准)
A = a_main['test']['MSE']
RES['improvements_vs_A'] = {
    'quarterly_fin18': (A-ladder['fin18']['test']['MSE'])/A*100,
    'full_fusion': (A-c_full['test']['MSE'])/A*100,
}
RES['improvements_within_C'] = {
    'deepseek_vs_fin18': (ladder['fin18']['test']['MSE']-ladder['fin18+deepseek']['test']['MSE'])/ladder['fin18']['test']['MSE']*100,
    'kronos_alone_vs_fin18': (ladder['fin18']['test']['MSE']-ladder['fin18+kronos16']['test']['MSE'])/ladder['fin18']['test']['MSE']*100,
    'full_vs_deepseek': (ladder['fin18+deepseek']['test']['MSE']-c_full['test']['MSE'])/ladder['fin18+deepseek']['test']['MSE']*100,
    'full_vs_fin18': (ladder['fin18']['test']['MSE']-c_full['test']['MSE'])/ladder['fin18']['test']['MSE']*100,
}

# ----------------------------------------------------------------------------
# 实验3: 5种子稳健性 (A线 & C线)
# ----------------------------------------------------------------------------
print('\n[3] 5种子稳健性')
seeds = [0, 1, 42, 2023, 2024]
def seed_stats(builder):
    vals = [builder(s) for s in seeds]
    arr = np.array(vals)
    return {'seeds': seeds, 'mse': [float(v) for v in vals],
            'mean': float(arr.mean()), 'std': float(arr.std(ddof=1)),
            'cv_pct': float(arr.std(ddof=1)/arr.mean()*100),
            'min': float(arr.min()), 'max': float(arr.max())}
RES['seed_A'] = seed_stats(lambda s: run(annual, afeat,'random','full',s)['test']['MSE'])
RES['seed_C'] = seed_stats(lambda s: run(dm, full_cols,'random','full',s)['test']['MSE'])
print(f"  A线: mean={RES['seed_A']['mean']:.6f} std={RES['seed_A']['std']:.6f} cv={RES['seed_A']['cv_pct']:.1f}%")
print(f"  C线: mean={RES['seed_C']['mean']:.6f} std={RES['seed_C']['std']:.6f} cv={RES['seed_C']['cv_pct']:.1f}%")

# ----------------------------------------------------------------------------
# 实验4: 时间外推划分 (无泄漏稳健性)
# ----------------------------------------------------------------------------
print('\n[4] 时间外推划分 (2018-2021训练 / 2022测试, 仅训练集拟合scaler)')
RES['timesplit'] = {
    'A_annual': run(annual, afeat,'time','train',42),
    'C_fin18': run(dm, financial,'time','train',42),
    'C_full': run(dm, full_cols,'time','train',42),
}
for k,v in RES['timesplit'].items():
    print(f"  {k:12s} ntest={v['n_test']:4d} testMSE={v['test']['MSE']:.6f}")
ts=RES['timesplit']
RES['timesplit_improvement'] = (ts['A_annual']['test']['MSE']-ts['C_full']['test']['MSE'])/ts['A_annual']['test']['MSE']*100

# ----------------------------------------------------------------------------
# 实验5: 仅训练集归一化 (随机划分下的无泄漏变体)
# ----------------------------------------------------------------------------
print('\n[5] 仅训练集归一化 (random split, train-only scaler)')
RES['trainonly_norm'] = {
    'C_fin18': run(dm, financial,'random','train',42),
    'C_full': run(dm, full_cols,'random','train',42),
}
for k,v in RES['trainonly_norm'].items():
    print(f"  {k:10s} testMSE={v['test']['MSE']:.6f}")

# ----------------------------------------------------------------------------
# 实验6: 剔除价格衍生特征 (回应循环论证)
# ----------------------------------------------------------------------------
print('\n[6] 剔除PE/PB/PS等价格衍生特征')
drop3 = ['pe_ratio','pb_ratio','ps_ratio']
drop5 = drop3 + ['avg_turnover_rate','price_volatility']
RES['drop_price'] = {
    'drop_pe_pb_ps': run(dm, [c for c in full_cols if c not in drop3],'random','full',42),
    'drop_5market': run(dm, [c for c in full_cols if c not in drop5],'random','full',42),
}
for k,v in RES['drop_price'].items():
    print(f"  {k:14s} feat={v['n_feat']} testMSE={v['test']['MSE']:.6f}")

# ----------------------------------------------------------------------------
# 实验7: Bootstrap 置信区间 (C线全融合 seed42 测试残差)
# ----------------------------------------------------------------------------
print('\n[7] Bootstrap 95% CI')
resid = np.array(c_full['_resid'])
rng = np.random.RandomState(42)
boot = [float(np.mean(rng.choice(resid, size=len(resid), replace=True)**2)) for _ in range(10000)]
RES['bootstrap_C_full'] = {'point': c_full['test']['MSE'],
                           'ci_low': float(np.percentile(boot,2.5)),
                           'ci_high': float(np.percentile(boot,97.5))}
print(f"  MSE={c_full['test']['MSE']:.6f} 95%CI=[{RES['bootstrap_C_full']['ci_low']:.6f}, {RES['bootstrap_C_full']['ci_high']:.6f}]")

# ----------------------------------------------------------------------------
# 实验8: 模态重要性分组
# ----------------------------------------------------------------------------
print('\n[8] 模态重要性分组')
imp = dict(c_full['importance'])
def group(c):
    if c.startswith('kronos_'): return 'kronos'
    if c == 'month': return 'calendar'
    if c in financial: return 'financial'
    return 'deepseek'
gsum = {}
for c,v in imp.items():
    gsum[group(c)] = gsum.get(group(c),0)+v
RES['modality_importance'] = {k: float(v) for k,v in gsum.items()}
RES['top15_importance'] = c_full['importance'][:15]
print('  '+'  '.join(f'{k}={v*100:.2f}%' for k,v in gsum.items()))

# ----------------------------------------------------------------------------
# 实验9: 超参数敏感性 (C线全融合)
# ----------------------------------------------------------------------------
print('\n[9] 超参数敏感性')
def run_hp(**kw):
    d = prep(dm, full_cols)
    X = d[full_cols].values.astype(float); y = d['total_market_value'].values.astype(float)
    sx=MinMaxScaler().fit(X); sy=MinMaxScaler().fit(y.reshape(-1,1))
    Xn=sx.transform(X); yn=sy.transform(y.reshape(-1,1)).flatten()
    itr,ite=train_test_split(np.arange(len(d)),test_size=0.3,random_state=42)
    p=dict(n_estimators=100,max_depth=6,learning_rate=0.1,random_state=42,n_jobs=-1); p.update(kw)
    m=XGBRegressor(**p); m.fit(Xn[itr],yn[itr])
    return float(np.mean((yn[ite]-m.predict(Xn[ite]))**2))
RES['hp_sensitivity'] = {
    'n_estimators': {str(v): run_hp(n_estimators=v) for v in [50,100,200,300]},
    'max_depth':    {str(v): run_hp(max_depth=v)    for v in [4,6,8,10]},
    'learning_rate':{str(v): run_hp(learning_rate=v) for v in [0.05,0.1,0.2,0.3]},
}
for k,d in RES['hp_sensitivity'].items():
    print(f"  {k}: "+'  '.join(f'{kk}={vv:.6f}' for kk,vv in d.items()))

# ----------------------------------------------------------------------------
# 实验10: Kronos PCA 真实解释方差
# ----------------------------------------------------------------------------
print('\n[10] Kronos PCA 解释方差')
raw = pd.read_parquet('kronos_integration/embeddings/quarterly_kronos_raw.parquet')
embc = [c for c in raw.columns if c.startswith('emb_') or c.startswith('dim_') or c.startswith('f')]
# 取数值列(排除id)
numc = [c for c in raw.columns if raw[c].dtype.kind in 'fc' and c not in ('year','quarter')]
emb_mat = raw[numc].values
from sklearn.preprocessing import StandardScaler
Z = StandardScaler().fit_transform(emb_mat)
p16 = PCA(n_components=16, random_state=42).fit(Z)
RES['pca'] = {'n_raw_dims': len(numc), 'evr16_sum': float(p16.explained_variance_ratio_.sum())}
print(f"  raw dims={len(numc)}  PCA16 解释方差={RES['pca']['evr16_sum']*100:.1f}%")

# ----------------------------------------------------------------------------
with open('paper/thesis_real_numbers.json','w',encoding='utf-8') as f:
    json.dump(RES, f, ensure_ascii=False, indent=2)
print('\n已写入 paper/thesis_real_numbers.json')
