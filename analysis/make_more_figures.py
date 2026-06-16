# -*- coding: utf-8 -*-
import json, warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['SimHei']; plt.rcParams['axes.unicode_minus']=False
import numpy as np, os
os.makedirs('paper/overleaf版论文/figure',exist_ok=True)
h=json.load(open('paper/thesis_hetero_numbers.json',encoding='utf-8'))
r=json.load(open('paper/thesis_real_numbers.json',encoding='utf-8'))

# 图5-3 异质性: 研发投入系数
groups=['规模大','规模小','研发强度高','研发强度低','高盈利','低盈利']
betas=[h['hetero'][g]['coef']['研发投入']['beta'] for g in groups]
fig,ax=plt.subplots(figsize=(7,4))
colors=['#C0504D','#4472C4','#C0504D','#4472C4','#C0504D','#4472C4']
ax.bar(groups,betas,color=colors,width=0.62)
for i,v in enumerate(betas): ax.text(i,v+0.03,f'{v:.2f}',ha='center',fontsize=9)
ax.set_ylim(0,2.2); plt.tight_layout(); plt.savefig('paper/overleaf版论文/figure/fig5-3_hetero.png',dpi=200); plt.close()

# 图5-4 模态重要性贡献
mi=r['modality_importance']
labels=['财务指标','文本AI指标','K线表征','季节控制']
vals=[mi['financial'],mi['deepseek'],mi['kronos'],mi['calendar']]
fig,ax=plt.subplots(figsize=(6,4.6))
colors=['#4472C4','#ED7D31','#A5A5A5','#FFC000']
w,_,at=ax.pie(vals,labels=labels,autopct='%1.1f%%',startangle=90,colors=colors,
              textprops={'fontsize':10},pctdistance=0.78)
plt.tight_layout(); plt.savefig('paper/overleaf版论文/figure/fig5-4_modality.png',dpi=200); plt.close()
print('生成 fig5-3_hetero.png, fig5-4_modality.png')
