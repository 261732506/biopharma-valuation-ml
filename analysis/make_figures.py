# -*- coding: utf-8 -*-
"""用真实实验数字 (thesis_real_numbers.json) 重新生成论文图，替换原先基于硬编码数据的图。"""
import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = 'd:/vscodeprojects/zhedalunwen0107'
FIG = f'{ROOT}/paper/overleaf版论文/figure'
R = json.load(open(f'{ROOT}/paper/thesis_real_numbers.json', encoding='utf-8'))
H = json.load(open(f'{ROOT}/paper/thesis_hetero.json', encoding='utf-8'))
C1, C2, C3 = '#2c6fbb', '#e08a1e', '#9aa0a6'

def save(fig, name):
    fig.tight_layout(); fig.savefig(f'{FIG}/{name}', dpi=150, bbox_inches='tight'); plt.close(fig)
    print('saved', name)

# fig4-1: 对标报告区间 vs 本文A线
fig, ax = plt.subplots(figsize=(6.5, 4))
labels = ['对标:non6\n(0.0034)', '对标:all18\n(0.0079)', '本文A线\n(0.004186)']
vals = [0.0034, 0.0079, R['A_annual_baseline']['test']['MSE']]
bars = ax.bar(labels, vals, color=[C3, C3, C1])
ax.axhspan(0.0034, 0.0079, color=C2, alpha=0.12, label='对标报告区间 0.0034–0.0079')
ax.set_ylabel('测试集MSE（归一化）'); ax.set_title('对标研究报告区间与本文A线复现结果')
for b, v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+0.0002, f'{v:.4f}', ha='center', fontsize=9)
ax.legend(); save(fig, 'fig4-1_replication_comparison.png')

# fig4-2: A线特征重要性 Top10
imp = R['A_annual_baseline']['importance'][:10][::-1]
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh([n for n, _ in imp], [v for _, v in imp], color=C1)
ax.set_xlabel('特征重要性'); ax.set_title('年度基准（A线）特征重要性 Top 10')
for i, (n, v) in enumerate(imp): ax.text(v+0.003, i, f'{v:.3f}', va='center', fontsize=8)
save(fig, 'fig4-2_feature_importance.png')

# fig6-1: 消融阶梯
lad = R['C_ablation_ladder']
labels = ['A线\n年度基准', '季度\n财务18', '+DeepSeek\n文本', '+Kronos\n(C线)', '(对照)财务\n+Kronos']
vals = [R['A_annual_baseline']['test']['MSE'], lad['fin18']['test']['MSE'],
        lad['fin18+deepseek']['test']['MSE'], lad['fin18+deepseek+kronos(full)']['test']['MSE'],
        lad['fin18+kronos16']['test']['MSE']]
cols = [C3, C1, C1, C1, C2]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
bars = ax.bar(labels, vals, color=cols)
ax.set_ylabel('测试集MSE（归一化）'); ax.set_title('核心对比与逐步消融')
for b, v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+0.00006, f'{v:.4f}', ha='center', fontsize=8.5)
ax.text(4, vals[4]+0.0003, '单加K线\n反而变差', ha='center', fontsize=8, color=C2)
save(fig, 'fig6-1_core_comparison.png')

# fig6-2: 模态重要性
mi = R['modality_importance']
fig, ax = plt.subplots(figsize=(6, 5))
order = ['financial', 'deepseek', 'kronos', 'calendar']
zh = {'financial': '财务与估值 77.70%', 'deepseek': 'DeepSeek文本 17.45%', 'kronos': 'Kronos K线 3.54%', 'calendar': 'month季节性 1.31%'}
ax.pie([mi[k] for k in order], labels=[zh[k] for k in order],
       colors=[C1, C2, '#5fae6b', C3], autopct='', startangle=90,
       wedgeprops=dict(width=0.45))
ax.set_title('C线特征重要性按模态分布'); save(fig, 'fig6-2_feature_importance_distribution.png')

# fig6-7: A vs C 三指标
A, Cc = R['A_annual_baseline']['test'], R['C_full']['test']
fig, ax = plt.subplots(figsize=(6.5, 4))
import numpy as np
x = np.arange(3); w = 0.35
ax.bar(x-w/2, [A['MSE'], A['RMSE'], A['MAE']], w, label='A线', color=C3)
ax.bar(x+w/2, [Cc['MSE'], Cc['RMSE'], Cc['MAE']], w, label='C线', color=C1)
ax.set_xticks(x); ax.set_xticklabels(['MSE', 'RMSE', 'MAE'])
ax.set_ylabel('归一化空间'); ax.set_title('A线与C线评价指标对比'); ax.legend()
save(fig, 'fig6-7_comprehensive_comparison.png')

# fig7-1: 种子敏感性
sA, sC = R['seed_A'], R['seed_C']
fig, ax = plt.subplots(figsize=(7, 4))
seeds = [str(s) for s in sA['seeds']]
ax.plot(seeds, sA['mse'], 'o-', color=C3, label=f"A线 (CV {sA['cv_pct']:.0f}%)")
ax.plot(seeds, sC['mse'], 's-', color=C1, label=f"C线 (CV {sC['cv_pct']:.0f}%)")
ax.set_xlabel('随机种子'); ax.set_ylabel('测试集MSE（归一化）')
ax.set_title('随机种子敏感性：A线 vs C线'); ax.legend(); ax.grid(alpha=0.3)
save(fig, 'fig7-1_robustness_seeds.png')

# fig7-5: 超参数敏感性
hp = R['hp_sensitivity']
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, (k, zh) in zip(axes, [('n_estimators', 'n_estimators'), ('max_depth', 'max_depth'), ('learning_rate', 'learning_rate')]):
    d = hp[k]; xs = list(d.keys()); ys = list(d.values())
    ax.plot(xs, ys, 'o-', color=C1)
    ax.set_title(zh); ax.set_xlabel('取值'); ax.set_ylabel('测试集MSE'); ax.grid(alpha=0.3)
fig.suptitle('C线全融合：模型超参数敏感性', y=1.02)
save(fig, 'fig7-5_hyperparameter_sensitivity.png')

print('\n全部图已用真实数据重新生成。')
