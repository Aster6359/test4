from pathlib import Path
import sys,json,hashlib,random,re,time
W=Path(__file__).resolve().parent
R=W.parents[2];B=R/'experiments/setce_baseline';D=R/'experiments/setce_cmi'
sys.path.insert(0,str(B))
data=R/'data/hotpotqa/hotpot_dev_distractor_v1.json'
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,v): (W/p).write_text(json.dumps(v,ensure_ascii=False,indent=1),encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lock():
    raw={g['_id']:g for g in load(data)}
    used=set();sources={}
    for p in sorted(R.rglob('*')):
        if p.suffix not in ('.csv','.json','.jsonl','.txt','.tsv','.log') or any(k in p.parts for k in ('.venv','models','reference',W.name)) or p==data:continue
        found=set(x.decode() for x in re.findall(rb'[0-9a-f]{24}',p.read_bytes())) & raw.keys()
        if found:sources[str(p.relative_to(R))]=len(found)
        used.update(found)
    def key(q):return re.sub(r'\W','',q.casefold())
    seen={key(raw[i]['question']) for i in used}|{key(g['question']) for g in load(B/'records.json')}
    pool=[]
    for i in sorted(raw.keys()-used):
        k=key(raw[i]['question'])
        if k not in seen:pool.append(i);seen.add(k)
    ids=random.Random(20261213).sample(pool,500)
    assert not used.intersection(ids)
    files=[data,B/'setce.pt',W.parent/'models.json',W.parent/'reasoning.py',D/'prepare.py',B/'pipeline.py',R/'experiments/dag_cmi/model.py']
    save('protocol.json',dict(seed=20261213,excluded=len(used),pool=len(pool),ids=ids,used=sorted(used),sources=sources,
        hashes={str(p.relative_to(R)):sha(p) for p in files},primary='4 sentences 192 tokens: recall, perfect; secondary 3/256 F1, 5/256 and full grid',fold='SHA256 id order mod 5; pretrained fold parameters, no refit',budgets=[[k,t] for k in range(2,6) for t in (128,192,256)]))
    print('excluded/pool',len(used),len(pool),flush=True)
    docs=[];rs=[]
    for i in ids:
        g=raw[i];idx=[]
        for title,ss in g['context']:
            idx.append(len(docs));docs.append(dict(title=title,text=''.join(ss)))
        rs.append(dict(id=i,question=g['question'],passages=idx))
    save('records.json',rs);save('documents.json',docs);save('splits.json',dict(evaluation=ids))
def run():
    if not (W/'protocol.json').exists():lock()
    import pipeline as pl
    import torch,numpy as np
    records=load(W/'records.json');docs=load(W/'documents.json')
    if not (W/'bi_rankings.json').exists():
        # Reuse upstream embed code with isolated I/O and original local weights.
        pl.read=lambda name:load(W/name)
        pl.save=save
        import types
        class Paths:
            def __truediv__(self,key):return (B if key.startswith('models') else W)/key
        pl.P=Paths();pl.embed();pl.P=B
    ids=load(W/'bi_rankings.json')
    inp=pl.Inputs(records,docs)
    model=pl.CrossEncoder(B/'models/deberta')
    model.load_state_dict(torch.load(B/'setce.pt',map_location='cpu',weights_only=True))
    model.to('cuda').eval()
    pred=load(W/'progress.json') if (W/'progress.json').exists() else []
    start=time.time();offset=len(pred)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for qi in range(offset,len(records)):
            rank=ids[qi]
            def score(ss):return pl.scores(model,inp,qi,[[rank[i] for i in s] for s in ss])[:,1].cpu().tolist()
            best,_=pl.beam_search(len(rank),score,2,20,1)
            pred.append(dict(id=records[qi]['id'],method='SetCE',passages=[rank[i] for i in best[0]]))
            if len(pred)%10==0:
                save('progress.json',pred);pl.log(f'SetCE {len(pred)}/500 {time.time()-start:.1f}s')
    save('predictions.json',pred)
if __name__=='__main__':run()
