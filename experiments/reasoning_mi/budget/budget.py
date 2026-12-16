from pathlib import Path
import sys,itertools,json
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'sweep'))
from sweep import P,D,generate,read,features,score,np,prompt
grid=list(itertools.product(range(2,6),(128,192,256)))
def main():
    models=read(P/'models.json')
    cache={};requests={};rows=[]
    for path in ['sweep','normalized']:
        for x in read(P/path/'plans.json'):
            cache[x['id'],tuple(x['indices'])]=x['prediction']
    for r,z,b,o in zip(read(D/'channels.json'),read(P/'predictions.json'),read(D/'joint_locked.json'),read(D/'answers.json'),strict=True):
        q=r['id'];assert q==z['id']==b['id']==o['id']
        cost={tuple(s):n for s,h,n in b['all_scores']}
        vals=score(features(r),tuple(map(np.array,models[z['fold']])),cost)
        for v in o['plans'].values():
            cache.setdefault((q,tuple(v['indices'])),v['answer'])
        ranks={name:sorted(cost,key=lambda s:(-round(values[s],12),cost[s],len(s),s)) for name,values in
               [('BM25',{s:sum(r['bm'][j] for j in s) for s in cost}),('Joint',{s:v[1] for s,v in vals.items()})]}
        for k,t in grid:
            feasible={s for s,c in cost.items() if len(s)<=k and c<=t}
            assert () in feasible
            for name,rank in ranks.items():
                s=next(x for x in rank if x in feasible)
                if (k,t)==(5,256):
                    assert list(s)==(z['selected']['Joint'] if name=='Joint' else o['plans']['BM25']['indices'])
                x=dict(id=q,k=k,budget=t,method=name,feasible=len(feasible)-1,indices=s,tokens=cost[s],nodes=len(s),bits=vals[s][1])
                rows.append(x)
                if (q,s) in cache:x['answer']=cache[q,s]
                else:requests.setdefault(prompt(r['q'],[r['nodes'][j] for j in s]),[]).append(x)
    assert len(rows)==9600
    print('No affordable sentence by token cap:',{t:sum(x['feasible']==0 for x in rows if x['k']==2 and x['method']=='Joint' and x['budget']==t) for t in (128,192,256)})
    print('new prompts',len(requests),flush=True)
    (W/'selection.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')
    texts=sorted(requests,key=len)
    for i,(text,answer) in enumerate(zip(texts,generate(texts),strict=True)):
        for x in requests[text]:x['answer']=answer
        if i%500==0:print(i,flush=True)
    (W/'plans.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':main()
