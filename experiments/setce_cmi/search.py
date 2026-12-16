"""Enumerate all affordable sentence subsets; decode answers only after selection."""
import itertools,sys
import numpy as np
from prepare import P,T,K,MODEL,prompt,read,save,log,words, B

def H(p):
    p=np.asarray(p,float)
    return -np.sum(p*np.log2(np.maximum(p,1e-300)),axis=-1)

def mi(p,c,ss):
    # Joint mass indexed by (set, observation pattern, answer hypothesis).
    p=np.asarray(p,float);c=np.asarray(c,float)
    assert np.isclose(p.sum(),1) and np.all(p>=0) and np.all((c>=0)&(c<=1))
    joint=np.broadcast_to(p,(len(ss),1,len(p)))
    for ix in np.asarray(ss,int).T:
        a=c[ix,None,:];joint=np.concatenate([joint*a,joint*(1-a)],axis=1)
    mass=joint.sum(-1);assert np.allclose(mass.sum(1),1)
    post=joint/np.maximum(mass[:,:,None],1e-300)
    v=H(p)-np.sum(mass*H(post),axis=1);assert np.all(v>=-1e-9)
    return np.maximum(v,0).tolist()

def select(r,tok):
    ns=r['nodes'];m=len(ns);p=r['prior'];c=r['prob']
    labels=[tuple(words(t+' '+s)) for t,_,s in ns]
    bits={():0.};costs={():r['base']}
    for k in range(1,min(K,m)+1):
        ss=[s for s in itertools.combinations(range(m),k) if len({labels[i] for i in s})==k]
        if not ss:continue
        texts=[prompt(r['q'],[ns[i] for i in s]) for s in ss]
        lens=[len(x) for x in tok(texts,truncation=False,verbose=False).input_ids]
        valid=[s for s,n in zip(ss,lens) if n<=T]
        costs.update({s:n for s,n in zip(ss,lens) if n<=T})
        if valid:bits.update(zip(valid,mi(p,c,valid)))
    single=[bits[(i,)] for i in range(m)];plans={}
    objectives={'CMI':lambda s:bits[s],'SingleIG':lambda s:sum(single[i] for i in s),
                'BM25':lambda s:sum(r['bm'][i] for i in s),
                'Lead':lambda s:sum(1/(1+ns[i][1]) for i in s),'Empty':lambda s:0}
    for name,score in objectives.items():
        w=max(bits,key=lambda s:(round(score(s),12),-costs[s],-len(s),tuple(-i for i in s)))
        # Post-hoc chain rule decomposition. The actual choice was exhaustive.
        a=();chain=[]
        while len(a)<len(w):
            j=max((i for i in w if i not in a),key=lambda i:(bits[tuple(sorted(a+(i,)))],-i))
            b=tuple(sorted(a+(j,)));d=bits[b]-bits[a];assert d>=-1e-9
            chain.append([j,d]);a=b
        plans[name]=dict(indices=list(w),bits=bits[w],tokens=costs[w],chain=chain)
    return dict(id=r['id'],plans=plans,single_bits=single,prior_bits=float(H(p)),feasible=len(bits))

def run(smoke):
    import torch
    from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
    torch.manual_seed(42);torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);rs=read(P/('smoke.json' if smoke else 'channels.json'));out=[];keys={};texts=[]
    for i,r in enumerate(rs):
        z=select(r,tok);out.append(z)
        for method,a in z['plans'].items():
            text=prompt(r['q'],[r['nodes'][j] for j in a['indices']]);assert len(tok(text).input_ids)==a['tokens']<=T
            if text not in keys:keys[text]=len(texts);texts.append(text)
            a['prompt_index']=keys[text]
        if i%50==0:log('search',i,'of',len(rs))
    save(P/('smoke_selected.json' if smoke else 'selected.json'),out);log('selections locked. unique prompts',len(texts))
    model=AutoModelForSeq2SeqLM.from_pretrained(MODEL,local_files_only=True).to('cuda').eval();pred=[]
    with torch.inference_mode():
        for start in range(0,len(texts),20):
            inp=tok(texts[start:start+20],padding=True,truncation=False,return_tensors='pt').to('cuda');assert inp.input_ids.shape[1]<=T
            with torch.autocast('cuda',dtype=torch.bfloat16):y=model.generate(**inp,max_new_tokens=32,do_sample=False,num_beams=1)
            pred+=tok.batch_decode(y,skip_special_tokens=True)
            if start%200==0:log('answers',start,len(texts))
    for z in out:
        for a in z['plans'].values():a['answer']=pred[a['prompt_index']]
    save(P/('smoke_answers.json' if smoke else 'answers.json'),out);log('answers complete')
if __name__=='__main__':run('--smoke' in sys.argv)
