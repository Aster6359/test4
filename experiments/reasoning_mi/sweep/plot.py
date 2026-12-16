import csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from pathlib import Path
p=Path(__file__).resolve().parent
r=list(csv.DictReader((p/'summary.csv').open(encoding='utf-8-sig')))[:10]
plt.rcParams.update({'font.family':FontProperties(family='sans-serif').get_name(),'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#a4b5c6','text.color':'#17334b','ytick.color':'#506880','xtick.color':'#506880'})
fig,axes=plt.subplots(2,2,figsize=(12,7))
fig.subplots_adjust(left=.07,right=.97,top=.81,bottom=.14,wspace=.21,hspace=.54)
fig.text(.065,.925,'推理信息权重对检索和问答的影响',fontsize=20,weight='bold')
fig.text(.065,.866,'HotpotQA   /   400 题   /   5 句与 256 Token 上限   /   虚线表示 λ = 0 的得分',color='#506880')
for ax,key,title,color in zip(axes.flat,['recall','perfect','chain','f1'],['支持事实召回率','完整命中率','两段推理链命中率（223 题）','答案 F1'],['#006a80','#006a80','#6a4a99','#b45022']):
    y=[float(x[key])*100 for x in r];i=y.index(max(y))
    ax.set_title(title+'  (%)',loc='left',fontsize=13,pad=9)
    ax.set_xticks(range(10),[x['weight'] for x in r]);ax.tick_params(length=0,pad=6)
    ax.grid(axis='y',color='#e5ecf1');ax.axhline(y[0],color='#8195ab',ls='--',lw=1)
    ax.plot(y,color=color,marker='o',lw=2);ax.margins(y=.28)
    ax.annotate(f'{y[i]:.2f}',(i,y[i]),xytext=(0,9),textcoords='offset points',ha='center',color=color,weight='bold')
fig.text(.065,.035,'横轴为测试权重 λ，按档位等距排列。各图纵轴范围不同。',color='#506880')
fig.savefig(p/'sensitivity.png',dpi=145)
