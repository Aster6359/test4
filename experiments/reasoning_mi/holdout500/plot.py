from pathlib import Path
import csv,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.colors import LinearSegmentedColormap
p=Path(__file__).resolve().parent
r=list(csv.DictReader((p/'paired.csv').open(encoding='utf-8-sig')))
plt.rcParams.update({'font.family':FontProperties(family='sans-serif').get_name(),'font.size':11,'axes.unicode_minus':False,'text.color':'#17334b','ytick.color':'#506880','xtick.color':'#506880'})
fig,axes=plt.subplots(1,4,figsize=(13,5))
fig.subplots_adjust(left=.05,right=.98,top=.7,bottom=.2,wspace=.22)
fig.text(.05,.89,'留出验证  |  联合互信息与 BM25 的得分差异',fontsize=20,weight='bold')
fig.text(.05,.79,'联合互信息减去 BM25，单位为百分点。蓝绿色为提高，橙色为下降。各图使用相同色阶。',color='#506880')
cmap=LinearSegmentedColormap.from_list('delta',['#ab3c12','#fff5eb','#eef4f6','#007679'])
from matplotlib.colors import TwoSlopeNorm
cmap=LinearSegmentedColormap.from_list('diff',['#b54717','#fff9f4','#006a70'])
for ax,key,title in zip(axes,['recall','perfect','chain','f1'],['支持事实召回率','完整命中率','两段推理链命中率','答案 F1']):
    a=[x for x in r if x['metric']==key]
    v=np.array([float(x['difference'])*100 for x in a]).reshape(4,3)
    ax.imshow(v,cmap=cmap,norm=TwoSlopeNorm(vmin=-18,vcenter=0,vmax=18),aspect='auto')
    for i,j in np.ndindex(v.shape):
        x=a[3*i+j];s='*' if float(x['low'])*float(x['high'])>0 else ''
        ax.text(j,i,f'{v[i,j]:+.2f}'+s,ha='center',va='center',color='white' if abs(v[i,j])>=10 else '#142a40')
    ax.set_title(title,pad=12);ax.set_xticks(range(3),[128,192,256]);ax.set_yticks(range(4),['2 句','3 句','4 句','5 句'])
    ax.tick_params(length=0,pad=5);ax.spines[:].set_visible(False)
chain_n=next(x['n'] for x in r if x['metric']=='chain')
fig.text(.05,.06,f'横轴为输入 Token 上限。* 表示逐题配对 95% 区间不含零，未校正多重比较。推理链统计 {chain_n} 题，其余统计 500 题。',fontsize=10)
fig.savefig(p/'budget.png',dpi=150)
