from budget import *
from reasoning import DATA,target,overlap
from evaluate import ans_metrics
import csv
def save(name,rows):
    with (W/name).open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
gs={x['_id']:x for x in read(DATA)}
rs={r['id']:r for r in read(D/'channels.json')}
ready=(W/'plans.json').exists()
rows=read(W/('plans.json' if ready else 'selection.json'))
last=None
for x in rows:
    q=x['id'];s=x['indices']
    if q!=last:
        r=rs[q];f=features(r);m,t,y,n,a,kind=target(r,f,gs[q]);last=q
    assert len(s)<=x['k'] and x['tokens']<=x['budget']
    hit=sum(int(y[i]) for i in s)
    link=bool(m and any(y[i] and f['refs'][a][i] for i in s))
    chain=link and any(y[i] and r['nodes'][i][0]==a for i in s)
    jac,dup=overlap([r['nodes'][i] for i in s])
    x.update(kind=kind,available=int(bool(m)),recall=hit/n,perfect=int(hit==n),precision=hit/max(1,len(s)),jaccard=jac,near_duplicate=dup,chain=int(chain),evidence_tokens=x['tokens']-r['base'])
    if ready:x['em'],x['f1']=ans_metrics(x['answer'],gs[q]['answer'])
if ready:save('per_question.csv',rows)
rng=np.random.default_rng(42)
ix={n:rng.integers(n,size=(5000,n)) for n in [400,223]}
summary=[];pairs=[]
for k,t in grid:
    sub=[x for x in rows if x['k']==k and x['budget']==t]
    assert len(sub)==800 and all(a['id']==b['id'] for a,b in zip(sub[::2],sub[1::2]))
    group=[dict(k=k,budget=t,method=z) for z in ('BM25','Joint')]
    for key in 'recall perfect precision tokens evidence_tokens nodes jaccard near_duplicate chain'.split()+(['em','f1'] if ready else []):
        v=np.array([x[key] for x in sub if key!='chain' or x['available']]).reshape(-1,2)
        for g,value in zip(group,v.mean(0)):g[key]=value
        d=v[:,1]-v[:,0];lo,hi=np.quantile(d[ix[len(d)]].mean(1),[.025,.975])
        pairs.append(dict(k=k,budget=t,metric=key,n=len(d),difference=d.mean(),low=lo,high=hi,wins=sum(d>0),losses=sum(d<0)))
    summary.extend(group)
    print(k,t, ' '.join('/'.join('%.2f'%(100*g[key]) for g in group) for key in ['recall','perfect','chain']+(['f1'] if ready else [])))
if ready:
    for g,ref in zip(summary[-2:],[[.8560892857142857,.550150086025086],[.8710892857142858,.5469254218004219]]):
        assert np.allclose([g['recall'],g['f1']],ref)
    save('summary.csv',summary);save('paired.csv',pairs)
