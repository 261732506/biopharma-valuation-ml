# -*- coding: utf-8 -*-
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.sans-serif']=['SimHei','Microsoft YaHei']; plt.rcParams['axes.unicode_minus']=False
FIG='d:/vscodeprojects/zhedalunwen0107/paper/overleaf版论文/figure'
C1,C2,CG,CK='#cfe3f7','#fde9cf','#d8f0d8','#f7d4d4'

def box(ax,x,y,w,h,t,fc):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.02',
                fc=fc,ec='#333',lw=1.2)); ax.text(x,y,t,ha='center',va='center',fontsize=10)
def arr(ax,x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=14,lw=1.2,color='#333'))

# fig5-2 模型架构
fig,ax=plt.subplots(figsize=(7.6,7)); ax.set_xlim(0,10); ax.set_ylim(0,11); ax.axis('off')
ax.text(5,10.5,'输入特征（96维统一特征空间）',ha='center',fontsize=11,weight='bold')
box(ax,1.7,9.4,2.7,0.9,'季度财务与估值\n18维',C1)
box(ax,4.3,9.4,2.4,0.9,'DeepSeek文本\n61维',C2)
box(ax,6.6,9.4,1.9,0.9,'季节性 month\n1维',CG)
box(ax,8.7,9.4,2.1,0.9,'Kronos K线\n16维',CK)
for x in [1.7,4.3,6.6,8.7]: arr(ax,x,8.95,5,8.2)
box(ax,5,7.7,4.6,0.9,'特征融合（96维）+ 全样本Min-Max归一化',CG); arr(ax,5,7.25,5,6.6)
box(ax,5,6.1,5.4,0.9,'随机70/30划分（与对标研究一致）',C1); arr(ax,5,5.65,5,5.0)
box(ax,5,4.5,4.4,1.0,'XGBoost\n(n\_estimators=100, max\_depth=6, lr=0.1)',CK); arr(ax,5,3.95,5,3.3)
box(ax,5,2.8,4.6,0.9,'季度市值估计（同期估值映射）',C2)
ax.text(5,1.6,'注：month为季度季节性控制变量；时间外推口径下的稳健性见第7章',
        ha='center',fontsize=8.5,color='#555')
fig.tight_layout(); fig.savefig(f'{FIG}/fig5-2_model_architecture.png',dpi=150,bbox_inches='tight'); plt.close(fig)
print('fig5-2 done')

# fig3-2 特征体系结构
fig,ax=plt.subplots(figsize=(8,4.6)); ax.set_xlim(0,10); ax.set_ylim(0,6); ax.axis('off')
ax.text(5,5.5,'96维统一特征体系',ha='center',fontsize=12,weight='bold')
box(ax,5,4.4,3.2,0.8,'季度多模态特征（96维）',CG)
for x in [1.7,4.3,6.6,8.6]: arr(ax,5,3.98,x,3.3)
box(ax,1.7,2.8,2.6,0.95,'财务与估值指标\n18维\n(ROE/研发/PE/PB/PS…)',C1)
box(ax,4.3,2.8,2.4,0.95,'DeepSeek文本\n61维\n(管线/审批/医保/评分)',C2)
box(ax,6.6,2.8,1.9,0.95,'季节性\nmonth 1维',CG)
box(ax,8.6,2.8,2.0,0.95,'Kronos K线\n16维\n(832→PCA16)',CK)
ax.text(5,0.9,'注：DeepSeek 61项中含3项近空冗余字段；Kronos PCA保留约81.9%方差',
        ha='center',fontsize=8.5,color='#555')
fig.tight_layout(); fig.savefig(f'{FIG}/fig3-2_feature_structure.png',dpi=150,bbox_inches='tight'); plt.close(fig)
print('fig3-2 done')
