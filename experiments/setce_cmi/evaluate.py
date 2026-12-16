"""Evaluate after selection: HotpotQA scores, redundancy proxies, paired tests."""
import csv,re,string,itertools
from collections import Counter
from statistics import mean
import numpy as np
from prepare import P,B,DATA,read,save,log,words

def norm(s):
    s=s.lower().translate(str.maketrans('','',string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s).split())

def ans_metrics(p,g):
    p,g=norm(p),norm(g);em=int(p==g);a,b=p.split(),g.split()
    if not em and {p,g}&{'yes','no','noanswer'}:return em,0.
    hits=sum((Counter(a)&Counter(b)).values())
    return em,2*hits/(len(a)+len(b)) if hits else 0.

def overlap(nodes):
    tokens=[set(words(n[2])) for n in nodes];vals=[];dups=set()
    for j,b in enumerate(tokens):
        for a in tokens[:j]:
            v=len(a&b)/max(1,len(a|b));vals.append(v)
            if v>=.8:dups.add(j)
    return mean(vals) if vals else 0.,len(dups)/max(1,len(nodes))

def run(chosen=None,answers=None):
    ids=read(B/'splits.json')['evaluation'];raw={r['_id']:r for r in read(DATA) if r['_id'] in ids}
    chosen=chosen or read(P/'selected.json');answers=answers or read(P/'answers.json');channels=read(P/'channels.json')
    assert len(chosen)==len(answers)==len(channels)==len(ids)==400
    rows=[];pairs=[];diagnostics=Counter()
    for a,z,r,x in zip(chosen,answers,channels,ids):
        assert a['id']==z['id']==r['id']==x and not {'answer','supporting_facts','gold'}&set(r)
        g=set(map(tuple,raw[x]['supporting_facts']));target=raw[x]['answer'];pool={tuple(n[:2]) for n in r['nodes']}
        diagnostics['contains_gold']+=int(g<=pool);diagnostics['gold_in_hypotheses']+=int(norm(target) in map(norm,r['hypotheses']))
        diagnostics['feasible_sets']+=a['feasible'];diagnostics['candidate_nodes']+=len(pool)
        diagnostics['same_as_single']+=a['plans']['CMI']['indices']==a['plans']['SingleIG']['indices']
        zero=ans_metrics(z['plans']['Empty']['answer'],target)[1]
        for m,s in a['plans'].items():
            output=z['plans'][m];assert {k:v for k,v in output.items() if k!='answer'}==s
            nodes=[r['nodes'][i] for i in s['indices']];facts={tuple(n[:2]) for n in nodes};hit=len(facts&g)
            em,f1=ans_metrics(output['answer'],target);jac,dup=overlap(nodes);nt=s['tokens']-r['base']
            rows.append(dict(id=x,method=m,recall=hit/len(g),perfect=int(g<=facts),precision=hit/max(1,len(facts)),
                near_duplicate=dup,exact_duplicate=(len(nodes)-len({tuple(words(n[2])) for n in nodes}))/max(1,len(nodes)),
                jaccard=jac,tokens=s['tokens'],evidence_tokens=nt,nodes=len(nodes),answer_em=em,answer_f1=f1,
                delta_f1=f1-zero,model_bits=s['bits'],non_support=len(facts-g)))
            pairs.append(dict(id=x,method=m,facts=sorted(facts),prediction=output['answer']))
    methods=list(chosen[0]['plans']);summary=[];by={(r['id'],r['method']):r for r in rows}
    for m in methods:
        rr=[r for r in rows if r['method']==m];avg={k:mean(r[k] for r in rr) for k in rr[0] if k not in ('id','method')}
        avg['f1_gain_pp_per_100_evidence_tokens']=10000*avg['delta_f1']/avg['evidence_tokens'] if avg['evidence_tokens'] else None
        summary.append(dict(method=m,n=len(rr),**avg))
    rng=np.random.default_rng(42);contrasts={}
    for m in [name for name in methods if name not in ('CMI','Empty')]:
        out={};contrasts['CMI_minus_'+m]=out
        for k in ['answer_f1','answer_em','perfect','recall','precision','tokens','nodes','near_duplicate','jaccard','model_bits']:
            d=np.array([by[x,'CMI'][k]-by[x,m][k] for x in ids]);bs=rng.choice(d,(10000,len(ids))).mean(1)
            out[k]=dict(difference=float(d.mean()),ci95=np.quantile(bs,[.025,.975]).tolist(),wins=int(sum(d>0)),losses=int(sum(d<0)))
    for name,value in [('per_question',rows),('summary',summary),('predictions',pairs),('contrasts',contrasts),('diagnostics',diagnostics)]:save(P/(name+'.json'),value)
    for name,table in [('summary',summary),('per_question',rows)]:
        with (P/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    log(diagnostics);log('evaluation complete')
if __name__=='__main__':run()
