from sweep import *
from reasoning import target,DATA,overlap
from evaluate import ans_metrics
import csv
def save(name,rows):
    with (W/name).open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rs={r['id']:r for r in read(D/'channels.json')}
gs={r['_id']:r for r in read(DATA)}
orig={(r['id'],r['method']):r for r in csv.DictReader((P/'metrics.csv').open(encoding='utf-8-sig'))}
rows=read(W/'plans.json');zero={};last={}
for x in rows:
    q=x['id'];r=rs[q];l=x['weight'];s=x['indices']
    if l==0:zero[q]=x
    else:
        assert x['extra_bits']>=last[q]['extra_bits']-1e-9 and x['answer_bits']<=last[q]['answer_bits']+1e-9
    last[q]=x
    f=features(r);m,t,y,n,a,kind=target(r,f,gs[q])
    hit=sum(int(y[i]) for i in s)
    link=bool(m and any(y[i] and f['refs'][a][i] for i in s))
    chain=link and any(y[i] and r['nodes'][i][0]==a for i in s)
    em,f1=ans_metrics(x['prediction'],gs[q]['answer'])
    jac,dup=overlap([r['nodes'][i] for i in s])
    x.update(kind=kind,available=int(bool(m)),changed=int(s!=zero[q]['indices']),nodes=len(s),recall=hit/n,perfect=int(hit==n),precision=hit/max(1,len(s)),jaccard=jac,near_duplicate=dup,link=int(link),chain=int(chain),em=em,f1=f1)
    if l in (0,1):
        ref=orig[q,['Answer','Joint'][l]]
        for k in 'tokens nodes recall perfect precision jaccard near_duplicate link chain em f1 available'.split():assert abs(x[k]-float(ref[k]))<1e-10
save('per_question.csv',rows)
summary=[];ci=[];rng=np.random.default_rng(42)
for group in ('all','bridge','comparison','available'):
    table=[[x for x in rows if x['weight']==l and (group=='all' or group==x['kind'] or group=='available' and x['available'])] for l in L]
    size=len(table[0]);ix=rng.integers(size,size=(5000,size))
    for l,sub in zip(L,table):
        d=dict(group=group,weight=l,n=size,changed=sum(x['changed'] for x in sub))
        for k in 'recall perfect precision nodes tokens jaccard near_duplicate em f1 answer_bits extra_bits link chain'.split():
            valid=[x for x in sub if k not in ('link','chain') or x['available']]
            d[k]=np.mean([x[k] for x in valid]) if valid else None
            if k in ('recall','perfect','f1','em','chain') and len(valid)==size:
                delta=np.array([x[k]-zero[x['id']][k] for x in sub])
                lo,hi=np.quantile(delta[ix].mean(1),[.025,.975])
                ci.append(dict(group=group,weight=l,metric=k,delta=delta.mean(),low=lo,high=hi,wins=sum(delta>0),losses=sum(delta<0)))
        d['chain_n']=len(valid);summary.append(d)
        if group=='all':print(l,d['changed'],*[round(d[k]*100,3) for k in ('recall','perfect','precision','chain','em','f1')],round(d['tokens'],2))
save('summary.csv',summary);save('paired.csv',ci)
