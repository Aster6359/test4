"""Frozen T5, no answer labels: estimate a discrete observation channel for each sentence."""
import os, json, itertools, math, time, sys, re, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
P=Path(__file__).resolve().parent
B=P.parent/'setce_baseline'
DATA=P.parents[1]/'data/hotpotqa/hotpot_dev_distractor_v1.json'
MODEL=Path(os.environ.get('T5_QA_MODEL',Path.home()/'.cache/huggingface/hub/models--valhalla--t5-base-qa-qg-hl/snapshots/0286be61d8d9de5650fdd21ed8923a7bc226e704'))
K,T,N,M=5,256,12,8

def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def save(f,o):Path(f).write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf-8')
def log(*args):print(time.strftime('%H:%M:%S'),*args,flush=True)
def words(s):return re.findall(r"[a-z0-9]+",s.lower())
def bm25(q,nodes):
    ds=[Counter(words(t+' '+s)) for t,i,s in nodes];df=Counter(w for d in ds for w in d);avg=sum(d.total() for d in ds)/len(ds) or 1
    return [sum(math.log((len(ds)+1)/(df[w]+.5))*d[w]*2.5/(d[w]+1.5*(.25+.75*d.total()/avg)) for w in sorted(set(words(q))) if w in d) for d in ds]
def prompt(q,nodes):return 'question: '+q+' context: '+' '.join(t+': '+s.strip() for t,i,s in sorted(nodes))
def records(tok):
    ids=read(B/'splits.json')['evaluation'];assert len(ids)==len(set(ids))==400
    docs=read(B/'documents.json');sel={p['id']:p['passages'] for p in read(B/'predictions.json') if p['method']=='SetCE'}
    data={r['_id']:(r['question'],dict(r['context'])) for r in read(DATA) if r['_id'] in ids}
    out=[]
    for x in ids:
        q,ctx=data[x];nodes=[]
        for d in sel[x]:
            title=docs[d]['title'];assert ''.join(ctx[title])==docs[d]['text']
            nodes.extend((title,i,s) for i,s in enumerate(ctx[title]) if s.strip())
        nodes.sort();scores=bm25(q,nodes);base=len(tok(prompt(q,[])).input_ids);assert base<T
        costs=[len(a)-base for a in tok([prompt(q,[n]) for n in nodes],truncation=False).input_ids]
        # Reserve one lead per selected paragraph, then fill on relevance. No annotations.
        order=sorted(range(len(nodes)),key=lambda i:(nodes[i][1]!=0,-scores[i],i))
        idx=sorted(i for i in order if base+costs[i]<=T);idx=sorted(sorted(idx,key=order.index)[:N]);assert idx
        out.append(dict(id=x,q=q,nodes=[nodes[i] for i in idx],bm=[scores[i] for i in idx],base=base,costs=[costs[i] for i in idx],before_cap=len(nodes)))
    return out

def softmax(v):
    a=np.exp(v-np.max(v));return a/a.sum()
def channel(logp):
    # Rows: question only, then question with each individual sentence. Units: mean natural log prob per answer token incl EOS.
    # Smoothed prior over generated hypotheses. A positive observation raises posterior odds in proportion to the reader's likelihood ratio (clipped).
    a=np.asarray(logp,dtype=np.float64);assert np.isfinite(a).all()
    prior=.5*softmax(a[0])+.5/a.shape[1]
    change=a[1:]-a[0];change-=np.sum(change*prior,axis=1,keepdims=True)
    prob=1/(1+np.exp(-np.clip(change,-6,6)))
    return prior,prob

def run(smoke=False):
    import torch
    from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
    from transformers.modeling_outputs import BaseModelOutput
    torch.set_num_threads(4);torch.manual_seed(42);assert torch.cuda.is_available()
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);rs=records(tok)
    if smoke:rs=rs[:6]
    log('prepared',len(rs),'questions');model=AutoModelForSeq2SeqLM.from_pretrained(MODEL,local_files_only=True).to('cuda').eval()
    prompts=[]
    for r in rs:
        r['offset']=len(prompts);prompts.append(prompt(r['q'],[]));prompts.extend(prompt(r['q'],[n]) for n in r['nodes'])
    @torch.inference_mode()
    def generate(texts):
        answers=[]
        for i in range(0,len(texts),24):
            inp=tok(texts[i:i+24],padding=True,return_tensors='pt').to('cuda');assert inp.input_ids.size(1)<=T
            with torch.autocast('cuda',dtype=torch.bfloat16):y=model.generate(**inp,max_new_tokens=32,num_beams=1,do_sample=False)
            answers+=tok.batch_decode(y,skip_special_tokens=True)
            if i%480==0:log('hypotheses',i,len(texts))
        return answers
    answers=generate(prompts)
    tasks=[]
    for r in rs:
        b=r.pop('offset');m=len(r['nodes']);a=answers[b:b+m+1];r['empty_prediction']=a[0]
        order=sorted(range(m),key=lambda i:-r['bm'][i]);opts={}
        for s in [a[0]]+[a[1+i] for i in order]+['yes','no']:
            key=' '.join(words(s))
            if key:opts.setdefault(key,s.strip())
        r['hypotheses']=list(opts.values())[:M];labels=tok(text_target=r['hypotheses'],truncation=True,max_length=33).input_ids
        r['logp']=[None]*(m+1)
        for i in range(m+1):tasks.append((r,i,prompts[b+i],labels))
    @torch.inference_mode()
    def score(part):
        inp=tok([t[2] for t in part],padding=True,return_tensors='pt').to('cuda')
        ids=[j for j,t in enumerate(part) for _ in t[3]];labels=[a for t in part for a in t[3]];length=max(map(len,labels))
        y=torch.tensor([a+[-100]*(length-len(a)) for a in labels],device='cuda');z=torch.tensor(ids,device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=model.get_encoder()(**inp).last_hidden_state
            dec=model._shift_right(y)
            logits=model(encoder_outputs=BaseModelOutput(last_hidden_state=h[z]),attention_mask=inp.attention_mask[z],decoder_input_ids=dec,use_cache=False).logits
        ll=-torch.nn.functional.cross_entropy(logits.float().transpose(1,2),y,reduction='none',ignore_index=-100).sum(1)/(y!=-100).sum(1)
        values=ll.cpu().tolist();k=0
        for r,i,_,ls in part:r['logp'][i]=values[k:k+len(ls)];k+=len(ls)
    for i in range(0,len(tasks),10):
        score(tasks[i:i+10]);
        if i%500==0:log('channels',i,len(tasks))
    for r in rs:
        prior,prob=channel(r['logp']);r.update(prior=prior.tolist(),prob=prob.tolist())
    save(P/('smoke.json' if smoke else 'channels.json'),rs);log('channels complete')
if __name__=='__main__':run('--smoke' in sys.argv)

