"""Paired Bayesian network for expected information from support verification."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import sys, json, hashlib, csv, itertools
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
D=P.parent/'setce_cmi'
sys.path.insert(0,str(D))
from prepare import read,DATA,words
from evaluate import norm,overlap

def encode(r):
    ns=r['nodes']; n=len(ns)
    labels=list(dict.fromkeys(norm(h) for h in r['hypotheses']))+[None]
    ix=[next(j for j,h in enumerate(r['hypotheses']) if norm(h)==t) for t in labels[:-1]]
    log=np.array(r['logp'])[:,ix]
    bm=np.array(r['bm']); bm=bm/max(bm.max(),1e-9)
    sets=[set(words(s)) for _,_,s in ns]
    def edge(i,j):
        a,b=ns[i][0],ns[j][0]
        bridge=a!=b and (a.lower() in ns[j][2].lower() or b.lower() in ns[i][2].lower())
        sim=len(sets[i]&sets[j])/max(1,len(sets[i]|sets[j]))
        return (int(bridge),sim,int(a==b))
    # Fixed disjoint edges avoid incompatible pairwise marginals.
    pairs=[]; left=set(range(n))
    for i,j in sorted(itertools.combinations(range(n),2),key=lambda z:edge(*z),reverse=True):
        if i in left and j in left and any(edge(i,j)):
            pairs.append((i,j));left-={i,j}
    parent={j:i for i,j in pairs}
    features=[]
    for k,t in enumerate(labels):
        other=t is None
        ll=np.zeros(n+1) if other else log[:,k]
        gain=np.clip(ll[1:]-ll[0],-6,6)
        match=[int(bool(t) and (' '+t+' ') in (' '+norm(a+' '+s)+' ')) for a,_,s in ns]
        feat=[]
        for j in range(n):
            i=parent.get(j)
            x=[1,bm[j],ns[j][1]==0,r['costs'][j]/50,other,match[j],gain[j],
               np.clip(ll[j+1],-8,0),bm[j]*match[j],k==0]
            if i is None:
                feat.append([x+[0]*14]*2)
            else:
                e=[1,*edge(i,j),match[i],gain[i],bm[i]]
                feat.append([x+e+e2 for e2 in ([0]*7,e)])
        features.append(feat)
    return dict(labels=labels,parent=parent,pairs=pairs,F=np.asarray(features,float))

def gold(r,f,g):
    facts=set(map(tuple,g['supporting_facts']))
    y=np.array([int(tuple(node[:2]) in facts) for node in r['nodes']])
    t=norm(g['answer'])
    return (f['labels'].index(t) if t in f['labels'] else len(f['labels'])-1,y,len(facts))

def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-30,30)))

def fit(train):
    X=[];Y=[];counts=np.ones(9)
    for f,(t,y,_) in train:
        counts[-1 if t==len(f['labels'])-1 else t]+=1
        for j,v in enumerate(y):
            X.append(f['F'][t,j,y[f['parent'][j]] if j in f['parent'] else 0]);Y.append(v)
    x=np.array(X);w=np.zeros(x.shape[1]); reg=4*np.eye(len(w))
    for _ in range(50):
        p=sigmoid(x@w)
        step=np.linalg.solve(x.T@((p*(1-p))[:,None]*x)+reg,x.T@(p-Y)+reg@w)
        w-=step
        if max(abs(step))<1e-8:break
    return counts,w

def distribution(f,counts,w):
    a=sigmoid(f['F']@w)
    p=np.r_[counts[:len(a)-1],counts[-1]];p/=p.sum()
    marg=a[:,:,0].copy(); pairs={}
    for i,j in f['pairs']:
        u=marg[:,i];v,z=a[:,j,0],a[:,j,1]
        pairs[i,j]=np.array([(1-u)*(1-v),(1-u)*v,u*(1-z),u*z]).T
        marg[:,j]=(1-u)*v+u*z
    return p,marg,pairs,a

def information(p,marg,pairs,sets):
    # Group subsets by number of intact pairs and singles. Marginalize omitted parents.
    single=np.stack([1-marg,marg],axis=-1).transpose(1,0,2)
    grouped={};out={}
    for s in sets:
        edges=[e for e in pairs if e[0] in s and e[1] in s]
        free=sorted(set(s).difference(*edges))
        grouped.setdefault((len(edges),len(free)),[]).append((s,edges,free))
    for (ne,nf),group in grouped.items():
        joint=p[None,:,None]
        for i in range(ne+nf):
            v=np.array([pairs[e[i]] if i<ne else single[l[i-ne]] for s,e,l in group])
            joint=(joint[:,:,:,None]*v[:,:,None,:]).reshape(len(group),len(p),-1)
        assert np.allclose(joint.sum(2),p)
        v=(joint*np.log2(joint/(p[None,:,None]*joint.sum(1,keepdims=True)))).sum((1,2))
        assert min(v)>-1e-9
        out.update((g[0],float(x)) for g,x in zip(group,v))
    return out

def select(r,f,cost,model):
    p,m,pairs,a=distribution(f,*model)
    plans={};scores={}
    for name,edges in [('DAG',pairs),('Independent',{})]:
        b=information(p,m,edges,cost)
        s=max(cost,key=lambda s:(round(b[s],12),-cost[s],-len(s),tuple(-i for i in s)))
        plans[name]=s;scores[name]=b
    return plans,scores,(p,m,pairs,a)

def run():
    rs=read(D/'channels.json'); locked=read(D/'joint_locked.json');base=read(D/'selected.json')
    assert len(rs)==len(locked)==len(base)==len(set(r['id'] for r in rs))==400
    raw={g['_id']:g for g in read(DATA)}
    fs=[encode(r) for r in rs];ys=[gold(r,f,raw[r['id']]) for r,f in zip(rs,fs)]
    order=sorted(range(len(rs)),key=lambda i:hashlib.sha256(rs[i]['id'].encode()).digest())
    folds={i:j%5 for j,i in enumerate(order)}
    models=[fit([(f,y) for i,(f,y) in enumerate(zip(fs,ys)) if folds[i]!=k]) for k in range(5)]
    rows=[];pred=[];diff=[];synergy=[];nll=[]
    for u,(r,f,lock,old) in enumerate(zip(rs,fs,locked,base)):
        assert r['id']==lock['id']==old['id']
        cost={tuple(s):n for s,h,n in lock['all_scores']}
        assert len(cost)==old['feasible'] and all(len(s)<=5 and n<=256 for s,n in cost.items())
        plans,sc,(p,m,pairs,a)=select(r,f,cost,models[folds[u]])
        plans.update({k:tuple(old['plans'][k]['indices']) for k in ['BM25','CMI']})
        t,y,total=ys[u];diff.append(plans['DAG']!=plans['Independent'])
        for e in pairs:
            if e in cost:
                synergy.append(sc['DAG'][e]-sum(sc['DAG'][i,] for i in e))
        idx=np.arange(len(y));par=[y[f['parent'][j]] if j in f['parent'] else 0 for j in idx]
        nll.append([-np.log2(np.where(y,v,1-v)).sum() for v in [a[t,idx,par],m[t]]])
        for name,s in plans.items():
            hit=sum(int(y[i]) for i in s)
            nodes=[r['nodes'][i] for i in s]
            jac,dup=overlap(nodes)
            rows.append(dict(id=r['id'],fold=folds[u],method=name,recall=hit/total,perfect=int(hit==total),
                precision=hit/max(1,len(s)),nodes=len(s),tokens=cost[s],near_duplicate=dup,jaccard=jac,
                dag_bits=sc['DAG'][s]))
        pred.append(dict(id=r['id'],fold=folds[u],question=r['q'],edges=f['pairs'],nodes=r['nodes'],selected=plans,
                         prior=p.tolist(),labels=f['labels'],conditional=a.tolist()))
    summary={}
    for name in plans:
        sub=[row for row in rows if row['method']==name]
        summary[name]={k:float(np.mean([row[k] for row in sub])) for k in rows[0] if k not in ('id','fold','method')}
    results=dict(n=len(rs),changed=sum(diff),feasible_pairs=len(synergy),positive_pairs=sum(v>1e-10 for v in synergy),
        support_nll_bits_per_question=dict(zip(['DAG','Independent'],np.mean(nll,axis=0).tolist())),metrics=summary)
    for name,obj in [('summary',results),('predictions',pred),('models',[[v.tolist() for v in model] for model in models])]:
        (P/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    with (P/'per_question.csv').open('w',newline='',encoding='utf-8-sig') as fh:
        w=csv.DictWriter(fh,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(json.dumps(results,indent=2))
if __name__=='__main__':run()
