"""Infer a bridge title M jointly with answer class T. Z is implicit."""
import sys,itertools,json,hashlib,re,csv
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'dag_cmi'))
import model as base
from model import np,read,D,DATA,sigmoid,overlap

def key(s):
    return ' '.join(re.findall(r'\w+',s.casefold()))

def mentions(title,s):
    name=key(re.sub(r'\s*\([^()]+\)$','',title))
    return len(name)>=3 and ' '+name+' ' in ' '+key(s)+' '

def features(r):
    f=base.encode(r)
    ns=r['nodes']
    titles=sorted(set(n[0] for n in ns))
    refs={a:[int(t!=a and mentions(a,s)) for t,_,s in ns] for a in titles}
    candidates=sorted([a for a in titles if any(refs[a])],key=lambda a:(mentions(a,r['q']),-sum(refs[a]),a))
    ms=[None]+candidates
    F=[]
    for a in ms:
        extra=np.array([[a is not None,t==a,refs[a][j] if a else 0,
                         any(refs[b][j] for b in candidates),t==a and i==0]
                        for j,(t,i,s) in enumerate(ns)],float)
        v=f['F']
        F.append(np.concatenate([v,np.broadcast_to(extra[:,None,:],(*v.shape[:-1],5))],axis=-1))
    f.update(ms=ms,refs=refs,F=np.concatenate(F),nt=len(f['labels']))
    return f

def target(r,f,g):
    t,y,n=base.gold(r,f,g)
    facts=g['supporting_facts'];ctx=dict(g['context'])
    dest={a for a,_ in facts for b,j in facts if a!=b and 0<=j<len(ctx.get(b,[])) and mentions(a,ctx[b][j])}
    a=next(iter(dest)) if all(0<=j<len(ctx.get(b,[])) for b,j in facts) and len(dest)==1 and g['type']=='bridge' else None
    m=f['ms'].index(a) if a in f['ms'] else 0
    return (m,t,y,n,a,g['type'])

def train(fs,ys,idx):
    count=np.ones((7,9));samples=[]
    for i in idx:
        f=fs[i];m,t,y,n,*_=ys[i]
        count[m,-1 if t==f['nt']-1 else t]+=1
        # base.fit counts T positions separately; only reuse its logistic regression.
        samples.append((dict(f,F=f['F'][m*f['nt']:(m+1)*f['nt']]),(t,y,n)))
    return count,base.fit(samples)[1]

def channel(f,params):
    c,w=params;nt=f['nt'];nm=len(f['ms'])
    p=c[:nm,[*range(nt-1),8]].copy()
    p/=p.sum()
    a=sigmoid(f['F']@w)
    mar=a[:,:,0].copy();pairs={}
    for i,j in f['pairs']:
        u=mar[:,i];v,z=a[:,j,0],a[:,j,1]
        pairs[i,j]=np.stack([(1-u)*(1-v),(1-u)*v,u*(1-z),u*z],1)
        mar[:,j]=(1-u)*v+u*z
    return p,mar,pairs

def mi(j):
    return (j*np.log2(j/(j.sum(1,keepdims=True)*j.sum(2,keepdims=True)))).sum((1,2))

def score(f,params,cost):
    p,m,pairs=channel(f,params)
    single=np.stack([1-m,m],axis=-1).transpose(1,0,2)
    groups={};out={}
    for s in cost:
        e=[a for a in pairs if set(a)<=set(s)]
        l=sorted(set(s).difference(*e))
        groups.setdefault((len(e),len(l)),[]).append((s,e,l))
    for (ne,nl),group in groups.items():
        j=np.broadcast_to(p.reshape(1,-1,1),(len(group),p.size,1))
        for i in range(ne+nl):
            v=np.array([pairs[e[i]] if i<ne else single[l[i-ne]] for s,e,l in group])
            j=(j[:,:,:,None]*v[:,:,None,:]).reshape(len(group),p.size,-1)
        assert np.allclose(j.sum(2),p.ravel())
        q=j.reshape(len(group),*p.shape,-1)
        joint=mi(j);ans=mi(q.sum(1));bridge=mi(q.sum(2))
        assert (joint+1e-9>=np.maximum(ans,bridge)).all()
        for (s,_,_),a,b,c in zip(group,ans,joint,bridge):
            out[s]=[float(a),float(b),float(c),float(b-a)]
    return out

def run():
    rs=read(D/'channels.json'); locks=read(D/'joint_locked.json')
    gs={g['_id']:g for g in read(DATA)}
    fs=[features(r) for r in rs];ys=[target(r,f,gs[r['id']]) for r,f in zip(rs,fs)]
    order=sorted(range(len(rs)),key=lambda i:hashlib.sha256(rs[i]['id'].encode()).digest())
    fold={i:k%5 for k,i in enumerate(order)}
    models=[train(fs,ys,[i for i in order if fold[i]!=k]) for k in range(5)]
    preds=[];rows=[];total=0
    for i,(r,f,lock) in enumerate(zip(rs,fs,locks)):
        assert r['id']==lock['id']
        cost={tuple(s):n for s,h,n in lock['all_scores']}
        total+=len(cost)
        v=score(f,models[fold[i]],cost)
        plans={name:max(cost,key=lambda s:(round(v[s][k],12),-cost[s],-len(s),tuple(-x for x in s))) for k,name in enumerate(['Answer','Joint'])}
        preds.append(dict(id=r['id'],question=r['q'],nodes=r['nodes'],fold=fold[i],M=f['ms'],T=f['labels'],selected=plans,
                          bits={name:v[s] for name,s in plans.items()}))
        m,t,y,n,a,kind=ys[i]
        for name,s in plans.items():
            hit=sum(int(y[j]) for j in s)
            link=any(y[j] and f['refs'][a][j] for j in s) if m else False
            chain=link and any(y[j] and r['nodes'][j][0]==a for j in s)
            jac,dup=overlap([r['nodes'][j] for j in s])
            rows.append(dict(id=r['id'],method=name,kind=kind,unique=int(a is not None),available=int(m!=0),
                recall=hit/n,perfect=int(hit==n),precision=hit/max(1,len(s)),tokens=cost[s],nodes=len(s),
                jaccard=jac,near_duplicate=dup,link=int(link),chain=int(chain),changed=int(plans['Answer']!=plans['Joint'])))
    assert total==82758
    for name,obj in [('predictions',preds),('models',[[c.tolist(),w.tolist()] for c,w in models]),('retrieval',rows)]:
        (P/(name+'.json')).write_text(json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print(total,[(k,sum(x[k] for x in rows[::2])) for k in ('unique','available','changed')])
if __name__=='__main__':run()


