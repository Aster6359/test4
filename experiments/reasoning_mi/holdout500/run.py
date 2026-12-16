from retrieve import *
import subprocess,itertools
sys.path.insert(0,str(W.parent/'sweep'))
from sweep import generate,read,score,features,np,prompt,MODEL
from prepare import words
def select():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    models=load(W.parent/'models.json')
    cfg=load(W/'protocol.json')
    ids=cfg['ids']
    fold={q:j%5 for j,q in enumerate(sorted(ids,key=lambda q:hashlib.sha256(q.encode()).digest()))}
    rs=load(W/'channels.json')
    assert [r['id'] for r in rs]==ids
    rows=[];total=0
    for j,r in enumerate(rs):
        q=r['id'];ns=r['nodes'];sig=[tuple(words(t+' '+s)) for t,_,s in ns]
        cost={():r['base']}
        for k in range(1,min(5,len(ns))+1):
            ss=[s for s in itertools.combinations(range(len(ns)),k) if len({sig[i] for i in s})==k]
            if not ss:continue
            texts=[prompt(r['q'],[ns[i] for i in s]) for s in ss]
            lens=tok(texts,truncation=False,verbose=False).input_ids
            cost.update({s:len(v) for s,v in zip(ss,lens) if len(v)<=256})
        total+=len(cost)
        f=features(r);assert len(f['ms'])<=7
        vals=score(f,tuple(map(np.array,models[fold[q]])),cost)
        ranks={name:sorted(cost,key=lambda s:(-round(values[s],12),cost[s],len(s),s)) for name,values in
               [('BM25',{s:sum(r['bm'][i] for i in s) for s in cost}),('Joint',{s:v[1] for s,v in vals.items()})]}
        for k,t in cfg['budgets']:
            feasible={s for s,c in cost.items() if len(s)<=k and c<=t}
            assert () in feasible
            for name,rank in ranks.items():
                s=next(x for x in rank if x in feasible)
                rows.append(dict(id=q,fold=fold[q],k=k,budget=t,method=name,feasible=len(feasible)-1,
                                 indices=s,tokens=cost[s],nodes=len(s),bits=vals[s][1]))
        if j%100==99:print('selected',j+1,total,flush=True)
    assert len(rows)==12000
    save('selection.json',rows)
def decode():
    rs={r['id']:r for r in load(W/'channels.json')}
    rows=load(W/'selection.json')
    groups={}
    for x in rows:
        r=rs[x['id']];text=prompt(r['q'],[r['nodes'][i] for i in x['indices']])
        groups.setdefault(text,[]).append(x)
    cache=W/'reader_cache.jsonl'
    answers={}
    if cache.exists():
        for line in cache.read_text(encoding='utf8').splitlines():
            t,a=json.loads(line);answers[t]=a
    pending=sorted([t for t in groups if t not in answers],key=len)
    print('new reader inputs',len(pending),flush=True)
    with cache.open('a',encoding='utf8') as h:
        for i,(t,a) in enumerate(zip(pending,generate(pending),strict=True)):
            answers[t]=a;h.write(json.dumps([t,a],ensure_ascii=False)+'\n')
            if i%250==0:h.flush();print('T5',i,flush=True)
    for t,group in groups.items():
        for x in group:x['answer']=answers[t]
    save('plans.json',rows)
if __name__=='__main__':
    cfg=load(W/'protocol.json')
    for p,h in cfg['hashes'].items():assert sha(R/p)==h
    assert not set(cfg['ids'])&set(cfg['used'])
    assert len(load(W/'predictions.json'))==500
    if not (W/'channels.json').exists():
        source=(D/'prepare.py').read_text(encoding='utf-8-sig').replace("B=P.parent/'setce_baseline'","B=P").replace("P.parents[1]/'data","P.parents[2]/'data").replace('==400','==500')
        assert '==500' in source and 'B=P\n' in source
        (W/'prepare500.py').write_text(source,encoding='utf8')
        subprocess.run([sys.executable,'-B','-u',str(W/'prepare500.py')],check=True)
    if not (W/'selection.json').exists():select()
    if not (W/'plans.json').exists():decode()
    subprocess.run([sys.executable,'-B','-u',str(W/'evaluate500.py')],check=True)
