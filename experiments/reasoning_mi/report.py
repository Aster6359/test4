from reasoning import *
from evaluate import ans_metrics
rows=read(P/'retrieval.json')
ans=read(P/'answers.json')
gs={g['_id']:g for g in read(DATA)}
invalid=set()
for x in rows:
    g=gs[x['id']]
    ctx=dict(g['context'])
    if any(not 0<=j<len(ctx.get(t,[])) for t,j in g['supporting_facts']):invalid.add(x['id'])
    x['em'],x['f1']=ans_metrics(ans[x['id']][x['method']],g['answer'])
print('invalid',len(invalid))
with (P/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as fh:
    w=csv.DictWriter(fh,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
rng=np.random.default_rng(42)
result={}
for group in ['all','bridge','comparison','unique','available']:
    sub=[(a,b) for a,b in zip(rows[::2],rows[1::2]) if group=='all' or a['kind']==group or a.get(group)]
    assert all(a['id']==b['id'] and a['method']=='Answer' and b['method']=='Joint' for a,b in sub)
    result[group]=d=dict(n=len(sub))
    ix=rng.integers(len(sub),size=(5000,len(sub)))
    for k in list(rows[0])[5:]:
        if k in ['link','chain'] and group not in ['unique','available']:continue
        z=np.array([[a[k],b[k]] for a,b in sub])
        delta=z[:,1]-z[:,0]
        d[k]=dict(zip(['Answer','Joint'],z.mean(0).tolist()),ci95=np.quantile(delta[ix].mean(1),[.025,.975]).tolist(),wins=int(sum(delta>0)),losses=int(sum(delta<0)))
        if group in ('all','available') and k in ('recall','perfect','f1','em','link','chain','tokens'):print(group,k,d[k])
(P/'summary.json').write_text(json.dumps(result,indent=2))
rs=read(D/'channels.json');models=read(P/'models.json')
checked=0
for r,z in zip(rs,read(P/'predictions.json')):
    n=len(r['nodes'])
    if n>7:continue
    f=features(r);c,w=map(np.array,models[z['fold']])
    p,_,_=channel(f,(c,w));a=sigmoid(f['F']@w)
    grid=np.array(list(itertools.product([0,1],repeat=n)))
    full=np.tile(p.ravel(),(len(grid),1))
    for i in range(n):
        v=a[:,i,grid[:,f['parent'][i]]].T if i in f['parent'] else a[:,i,0]
        full*=np.where(grid[:,i,None],v,1-v)
    assert np.allclose(full.sum(0),p.ravel())
    for name,s in z['selected'].items():
        q=np.zeros((2**len(s),p.size))
        np.add.at(q,grid[:,s]@(2**np.arange(len(s))),full)
        j=q.reshape(-1,*p.shape)
        def H(v):return -(v*np.log2(v)).sum()
        def I(v):return H(v.sum(0))+H(v.sum(1))-H(v)
        assert np.allclose([I(j.sum(1)),I(q),I(j.sum(2))],z['bits'][name][:3],atol=1e-10,rtol=0)
        checked+=1
print('verified',checked)
