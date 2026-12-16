"""Secondary diagnostic: joint-context T5 posterior on the same finite answer list.
This is a realized entropy difference, NOT expected CMI. Reuse the locked controls.
"""
from prepare import P,K,T,MODEL,prompt,read,save,log,words
from search import H
import torch,numpy as np,itertools
from transformers import AutoModelForSeq2SeqLM,AutoTokenizer
from transformers.modeling_outputs import BaseModelOutput

@torch.inference_mode()
def run():
    torch.set_num_threads(4);torch.manual_seed(42)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    rs=read(P/'channels.json');locked=read(P/'selected.json');tasks=[];scored=[{} for _ in rs];labels=[]
    for j,r in enumerate(rs):
        ns=r['nodes'];sig=[tuple(words(t+' '+s)) for t,_,s in ns]
        labels.append(tok(text_target=r['hypotheses'],truncation=False).input_ids)
        ss=[s for k in range(min(K,len(ns))+1) for s in itertools.combinations(range(len(ns)),k) if len({sig[i] for i in s})==k]
        ids=tok([prompt(r['q'],[ns[i] for i in s]) for s in ss],truncation=False,verbose=False).input_ids
        start=len(tasks);tasks.extend((j,s,x) for s,x in zip(ss,ids) if len(x)<=T)
        assert len(tasks)-start==locked[j]['feasible'] and locked[j]['id']==r['id']
    log('matched joint tasks',len(tasks));tasks.sort(key=lambda x:(max(map(len,labels[x[0]]))//5,len(x[2])))
    model=AutoModelForSeq2SeqLM.from_pretrained(MODEL,local_files_only=True, dtype=torch.bfloat16).to('cuda').eval()
    # Reuse encoder state per prompt; only compute decoder vocabulary logits at actual target positions.
    for start in range(0,len(tasks),24):
        part=tasks[start:start+24];width=max(len(x[2]) for x in part)
        x=torch.tensor([v+[tok.pad_token_id]*(width-len(v)) for j,s,v in part],device='cuda');mask=x.ne(tok.pad_token_id).long()
        enc=model.get_encoder()(input_ids=x,attention_mask=mask).last_hidden_state
        ys=[a for j,s,v in part for a in labels[j]];length=max(map(len,ys))
        target=torch.tensor([a+[-100]*(length-len(a)) for a in ys],device='cuda')
        owner=torch.tensor([i for i,(j,s,v) in enumerate(part) for _ in labels[j]],device='cuda')
        dec=model._shift_right(target);out=model.get_decoder()(input_ids=dec,encoder_hidden_states=enc[owner],encoder_attention_mask=mask[owner],use_cache=False).last_hidden_state
        if model.config.tie_word_embeddings:out=out*(model.model_dim**-.5)
        keep=target.ne(-100);lp=torch.zeros_like(target,dtype=torch.float32)
        lp[keep]=-torch.nn.functional.cross_entropy(model.lm_head(out[keep]).float(),target[keep],reduction='none')
        z=lp.sum(1).cpu().numpy().astype(float);assert np.isfinite(z).all();offset=0
        for j,s,v in part:
            a=z[offset:offset+len(labels[j])];offset+=len(a);p=np.exp(a-np.logaddexp.reduce(a));scored[j][s]=(float(H(p)),len(v))
        if start%4800==0:log('joint scoring',start,len(tasks))
    extra=[];texts=[];lookup={}
    for r,d in zip(rs,scored):
        h0=d[()][0];plans={};ns=r['nodes']
        # Lead cycling across paragraphs in SetCE output order, not a learned sentence score.
        ranks=source[r['id']];order=sorted(range(len(ns)),key=lambda i:(ns[i][1],ranks.index(ns[i][0])))
        fill=()
        for i in order:
            s=tuple(sorted(fill+(i,)))
            if s in d:fill=s
        for name,w in [('JointEntropy',min(d,key=lambda s:(d[s][0],d[s][1],len(s),s))),('SetCE_Order',fill)]:
            text=prompt(r['q'],[ns[i] for i in w]);idx=lookup.setdefault(text,len(texts))
            if idx==len(texts):texts.append(text)
            plans[name]=dict(indices=list(w),tokens=d[w][1],realized_drop=h0-d[w][0],prompt_index=idx)
        extra.append(dict(id=r['id'],plans=plans,all_scores=[[list(s),h,n] for s,(h,n) in d.items()]))
    save(P/'joint_locked.json',extra);log('locked joint plans',len(texts));del model;torch.cuda.empty_cache()
    model=AutoModelForSeq2SeqLM.from_pretrained(MODEL,local_files_only=True).to('cuda').eval();answers=[]
    for start in range(0,len(texts),20):
        inp=tok(texts[start:start+20],padding=True,truncation=False,return_tensors='pt').to('cuda');assert inp.input_ids.shape[1]<=T
        with torch.autocast('cuda',dtype=torch.bfloat16):y=model.generate(**inp,max_new_tokens=32,num_beams=1,do_sample=False)
        answers.extend(tok.batch_decode(y,skip_special_tokens=True))
    for z in extra:
        for a in z['plans'].values():a['answer']=answers[a['prompt_index']]
        del z['all_scores']
    save(P/'joint_answers.json',extra);log('joint complete')
if __name__=='__main__':
    from prepare import B
    docs=read(B/'documents.json');source={p['id']:[docs[i]['title'] for i in p['passages']] for p in read(B/'predictions.json') if p['method']=='SetCE'}
    run()
