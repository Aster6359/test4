from sweep import *
import csv
def load(path):
    return {(float(x['weight']),x['id']):x for x in csv.DictReader(path.open(encoding='utf-8-sig'))}
r=load(W/'per_question.csv');b=load(P/'sweep'/'per_question.csv')
ids=[q for l,q in r if l==0]
assert len(ids)==400
ratios=[float(r[0,q]['H_T'])/float(r[0,q]['H_M_given_T']) for q in ids if float(r[0,q]['H_M_given_T'])>0]
print('nonzero',len(ratios),'ratio percentiles',np.percentile(ratios,[25,50,75]))
rng=np.random.default_rng(42)
with (W/'vs_joint.csv').open('w',encoding='utf-8-sig',newline='') as h:
    w=csv.writer(h);w.writerow(['alpha','metric','n','delta','lo','hi','wins','losses'])
    for l in L:
        for k in ('recall','perfect','chain','f1','em'):
            d=np.array([float(r[l,q][k])-float(b[1,q][k]) for q in ids if k!='chain' or r[l,q]['available']=='1'])
            lo,hi=np.quantile(rng.choice(d,(5000,len(d))).mean(1),[.025,.975])
            w.writerow([l,k,len(d),d.mean(),lo,hi,sum(d>0),sum(d<0)])
            if l in (.3,.4,.5) and k in ('recall','f1'):print(l,k,np.round(np.array([d.mean(),lo,hi])*100,3))
for l in (.3,.4):
    print('equiv',l,np.percentile(ratios,50)*l/(1-l))
for g in ('bridge','comparison'):
    sub=[x for x in csv.DictReader((W/'summary.csv').open(encoding='utf-8-sig')) if x['group']==g]
    print(g,[(x['weight'],round(float(x['recall'])*100,2),round(float(x['f1'])*100,2)) for x in sub[:6]])
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
plt.rcParams.update({'font.family':FontProperties(family='sans-serif').get_name(),'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#a4b5c6','text.color':'#17334b','ytick.color':'#506880','xtick.color':'#506880'})
fig,axes=plt.subplots(2,2,figsize=(12,7))
fig.subplots_adjust(left=.07,right=.97,top=.81,bottom=.14,wspace=.21,hspace=.54)
fig.text(.065,.925,'归一化后，推理信息权重如何影响检索与问答',fontsize=19,weight='bold')
fig.text(.065,.866,'实线为归一化结果，虚线为原始联合互信息（λ = 1）。每题最多 5 句，输入不超过 256 Token。',color='#506880')
for ax,key,title,color in zip(axes.flat,['recall','perfect','chain','f1'],['支持事实召回率','完整命中率','两段推理链命中率（223 题）','答案 F1'],['#006a80','#006a80','#6a4a99','#b45022']):
    sub=[q for q in ids if key!='chain' or r[0,q]['available']=='1']
    y=[100*np.mean([float(r[l,q][key]) for q in sub]) for l in L];i=y.index(max(y))
    ax.set_title(title+'  (%)',loc='left',fontsize=13,pad=9)
    ax.set_xticks(L);ax.tick_params(length=0,pad=6)
    ax.grid(axis='y',color='#e5ecf1');ax.axhline(np.mean([float(b[1,q][key]) for q in sub])*100,color='#8195ab',ls='--',lw=1.4)
    ax.plot(L,y,color=color,marker='o',lw=2);ax.margins(y=.28)
    ax.annotate(f'{y[i]:.2f}',(L[i],y[i]),xytext=(0,9),textcoords='offset points',ha='center',color=color,weight='bold')
fig.text(.065,.035,'横轴为归一化推理权重 α。除推理链指标外均统计 400 题。中间变量条件熵为零时仅按答案信息选句。',color='#506880')
fig.savefig(W/'normalized.png',dpi=140)
