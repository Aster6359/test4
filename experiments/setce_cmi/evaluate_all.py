"""Merge frozen predictions then score all arms with identical evaluation code."""
from prepare import P,read,save
from search import mi
import evaluate

def main():
    inputs=read(P/'channels.json');base=read(P/'selected.json');decoded=read(P/'answers.json')
    extra=read(P/'joint_locked.json');output=read(P/'joint_answers.json')
    assert len(inputs)==len(base)==len(decoded)==len(extra)==len(output)==400
    for r,a,z,b,y in zip(inputs,base,decoded,extra,output):
        assert r['id']==a['id']==z['id']==b['id']==y['id']
        assert len(b['all_scores'])==a['feasible']
        for method,s in b['plans'].items():
            pred=y['plans'][method];assert {k:v for k,v in pred.items() if k!='answer'}==s
            f=tuple(s['indices']);s['bits']=mi(r['prior'],r['prob'],[f])[0] if f else 0.
            a['plans'][method]=s;z['plans'][method]=dict(s,answer=pred['answer'])
    evaluate.run(base,decoded)
if __name__=='__main__':main()
