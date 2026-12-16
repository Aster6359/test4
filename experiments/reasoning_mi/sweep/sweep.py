import sys,json
from pathlib import Path
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent))
from reasoning import P,D,read,features,score,np
from prepare import MODEL,prompt
L=[0,.1,.25,.5,.75,1,1.5,2,3,4]
def generate(texts):
    import torch
    from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
    torch.manual_seed(42);torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=AutoModelForSeq2SeqLM.from_pretrained(MODEL,local_files_only=True).to('cuda').eval()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(texts),20):
            chunk=texts[i:i+20]
            inp=tok(chunk,padding=True,truncation=False,return_tensors='pt').to('cuda')
            assert inp.input_ids.shape[1]<=256
            y=model.generate(**inp,max_new_tokens=32,num_beams=1,do_sample=False)
            yield from tok.batch_decode(y,skip_special_tokens=True)

def main():
    models=read(P/'models.json');out=[];count=0;cache={};pending={}
    old=read(P/'answers.json')
    for r,z,b in zip(read(D/'channels.json'),read(P/'predictions.json'),read(D/'joint_locked.json'),strict=True):
        q=r['id'];assert q==z['id']==b['id']
        cost={tuple(s):n for s,h,n in b['all_scores']}
        count+=len(cost)
        vals=score(features(r),tuple(map(np.array,models[z['fold']])),cost)
        def text(s):return prompt(r['q'],[r['nodes'][j] for j in s])
        for m in ['Answer','Joint']:
            k=text(z['selected'][m]);ans=old[q][m]
            assert cache.setdefault(k,ans)==ans
        for l in L:
            s=max(cost,key=lambda s:(round(vals[s][0]+l*vals[s][3],12),-cost[s],-len(s),tuple(-j for j in s)))
            if l in (0,1):assert list(s)==z['selected'][['Answer','Joint'][l]]
            assert len(s)<=5 and cost[s]<=256
            row=dict(id=q,fold=z['fold'],weight=l,indices=s,tokens=cost[s],answer_bits=vals[s][0],extra_bits=vals[s][3])
            out.append(row);pending.setdefault(text(s),[]).append(row)
    assert count==82758 and len(out)==4000
    new=[t for t in pending if t not in cache]
    print('distinct inputs, new inputs:',len(pending),len(new),flush=True)
    cache.update(zip(new,generate(new),strict=True))
    for k,rows in pending.items():
        for row in rows:row['prediction']=cache[k]
    (W/'plans.json').write_text(json.dumps(out,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':main()
