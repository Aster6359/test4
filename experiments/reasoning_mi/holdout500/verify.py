from retrieve import W,load,sha,R,data
from collections import Counter
from statistics import mean
import csv,sys
sys.path.insert(0,str(R/'experiments/setce_cmi'))
from prepare import MODEL,prompt
from transformers import AutoTokenizer
cfg=load(W/'protocol.json');ids=set(cfg['ids'])
assert len(ids)==500 and not ids.intersection(cfg['used'])
for path,h in cfg['hashes'].items():assert sha(R/path)==h
gs={r['_id']:r for r in load(data) if r['_id'] in ids}
rows=load(W/'plans.json')
rs={r['id']:r for r in load(W/'channels.json')}
assert set(rs)==set(gs)==ids
assert all(not set(r).intersection({'answer','supporting_facts','type'}) for r in rs.values())
assert len(rows)==12000 and len({(r['id'],r['k'],r['budget'],r['method']) for r in rows})==12000
texts={};scores={}
for x in rows:
    q=x['id'];s=x['indices'];ns=rs[q]['nodes']
    assert len(set(s))==len(s)<=x['k'] and x['tokens']<=x['budget']
    txt=prompt(rs[q]['q'],[ns[i] for i in s])
    assert texts.setdefault(txt,(x['tokens'],x['answer']))==(x['tokens'],x['answer'])
    g=set(map(tuple,gs[q]['supporting_facts']));e={tuple(ns[i][:2]) for i in s}
    scores.setdefault((x['k'],x['budget'],x['method']),[]).append((len(g&e)/len(g),g<=e))
tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
for t,v in zip(texts,tok(list(texts),truncation=False,verbose=False).input_ids,strict=True):assert len(v)==texts[t][0]
for x in csv.DictReader((W/'summary.csv').open(encoding='utf-8-sig')):
    values=scores[int(x['k']),int(x['budget']),x['method']]
    assert len(values)==500
    for i,k in enumerate(['recall','perfect']):assert abs(mean(v[i] for v in values)-float(x[k]))<1e-10
print('verified',len(rows),len(texts),Counter(g['type'] for g in gs.values()))
print('no feasible',sum(x['feasible']==0 for x in rows))
print('candidate pool contains all',sum(set(map(tuple,gs[q]['supporting_facts']))<={tuple(n[:2]) for n in r['nodes']} for q,r in rs.items()))
