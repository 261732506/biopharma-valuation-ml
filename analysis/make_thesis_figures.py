# -*- coding: utf-8 -*-
import json, warnings
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['SimHei']; plt.rcParams['axes.unicode_minus']=False
import os
os.makedirs('paper/overleaf版论文/figure',exist_ok=True)
r=json.load(open('paper/thesis_real_numbers.json',encoding='utf-8'))

# 图1: 价值驱动因素相对重要性(前8)
top=r['top15_importance'][:8]
names={'rd_expense':'研发投入','quick_ratio':'速动比率','pb_ratio':'市净率','netprofit_margin':'销售净利率',
       'ps_ratio':'市销率','rd_to_revenue':'研发强度','revenue_growth':'营业收入增长率','gross_margin':'毛利率'}
labels=[names.get(x[0],x[0]) for x in top][::-1]; vals=[x[1] for x in top][::-1]
fig,ax=plt.subplots(figsize=(7,4.2))
bars=ax.barh(labels,vals,color='#4472C4'); bars[-1].set_color('#C0504D')
for i,v in enumerate(vals): ax.text(v+0.003,i,f'{v:.3f}',va='center',fontsize=9)
ax.set_xlim(0,0.22); plt.tight_layout(); plt.savefig('paper/overleaf版论文/figure/fig5-1_importance.png',dpi=200); plt.close()

# 图2: 不同模型的估值精度
L=r['C_ablation_ladder']
models=['年度基准\n(A线)','季度财务\n基准','+文本AI','+文本+K线\n(完整方案)']
mse=[r['A_annual_baseline']['test']['MSE'],L['fin18']['test']['MSE'],
     L['fin18+deepseek']['test']['MSE'],L['fin18+deepseek+kronos(full)']['test']['MSE']]
fig,ax=plt.subplots(figsize=(7,4.2))
colors=['#999999','#4472C4','#4472C4','#C0504D']
bars=ax.bar(models,mse,color=colors,width=0.6)
for b,v in zip(bars,mse): ax.text(b.get_x()+b.get_width()/2,v+0.00008,f'{v:.4f}',ha='center',fontsize=9)
ax.set_ylim(0,0.0048); plt.tight_layout(); plt.savefig('paper/overleaf版论文/figure/fig5-2_accuracy.png',dpi=200); plt.close()
print('生成: fig5-1_importance.png, fig5-2_accuracy.png')
