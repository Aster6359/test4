"""HotpotQA paragraph-level, paper-v2 method baseline (local-scale profile).
Stages: official train split -> Contriever -> ListCE -> SetCE and ParaSet -> retrieval evaluation.
No gain, no sufficiency BCE, no sentence-level substitutions. See protocol.json for deviations.
"""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
import sys,json,time,random,itertools,hashlib,traceback,math
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer,AutoModel
from core import construct_sets,compatibility_loss,beam_search,ParaSet,CrossEncoder,retrieval_metrics
P=Path(__file__).resolve().parent;ROOT=P.parents[1];DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(4)
C={'seed':20261212,'train_limit':2048,'internal_dev':500,'eval_limit':400,'max_tokens':512,
 'microbatch':2,'query_accumulation':2,'list_epochs':1,'set_epochs':1,'para_epochs':5,
 'list_lr':1e-5,'set_lr':5e-6,'para_lr':1e-5,'set_margin':.5,'para_margin':.1,
 'adjacent_weight':.2,'weight_decay':.01,'beam':2,'max_set_size':20,'proposals':80,'per_kind':2}
def save(n,x):(P/n).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def read(n):return json.loads((P/n).read_text(encoding='utf-8'))
def log(s):print(time.strftime('%Y-%m-%d %H:%M:%S'),s,flush=True)
def status(stage,state='running',**kwargs):
 save('status.json',{'stage':stage,'state':state,'updated':time.strftime('%Y-%m-%d %H:%M:%S'),**kwargs})
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def prepare():
 import pyarrow.parquet as pq
 log('PREPARE loading official train parquet')
 source=[]
 for f in sorted((P/'data').glob('train-*.parquet')):source.extend(pq.read_table(f).to_pylist())
 assert len(source)==90447
 random.Random(C['seed']).shuffle(source)
 selected=[('internal_dev',r) for r in source[:500]]+[('train',r) for r in source[500:500+C['train_limit']]]
 official=json.loads((ROOT/'data/hotpotqa/hotpot_dev_distractor_v1.json').read_text(encoding='utf-8'))
 # Reuse inspected v4 IDs for this engineering baseline, preserving unused final-test reserve.
 ids=set(json.loads((ROOT/'experiments/set_ig_v4/splits.json').read_text(encoding='utf-8'))['test'])
 selected += [('evaluation',r) for r in official if r['_id'] in ids]
 assert len(selected)==C['train_limit']+500+400
 docs=[];lookup={};records=[]
 for split,r in selected:
  if isinstance(r['context'],dict):ctx=list(zip(r['context']['title'],r['context']['sentences']));sf=set(r['supporting_facts']['title'])
  else:ctx=r['context'];sf={f[0] for f in r['supporting_facts']}
  passages=[];gold=[]
  for title,ss in ctx:
   text=''.join(ss);key=(title,text)
   if key not in lookup:lookup[key]=len(docs);docs.append({'id':len(docs),'title':title,'text':text})
   did=lookup[key];passages.append(did)
   if title in sf:gold.append(did)
  assert len(set(gold))==len(sf)>0
  records.append({'id':r.get('_id',r.get('id')),'question':r['question'],'split':split,'passages':passages,'gold':sorted(gold)})
 assert len({r['id'] for r in records})==len(records)
 save('documents.json',docs);save('records.json',records);save('config.json',C)
 save('splits.json',{s:[r['id'] for r in records if r['split']==s] for s in ['train','internal_dev','evaluation']})
 save('protocol.json',{
  'paper':'https://arxiv.org/html/2607.05712v2','level':'independent paper-method implementation; local-scale retrieval baseline, not official code or table reproduction',
  'matched':['paragraph units','official train with internal500 held out','Contriever 768dim mean embeddings','DeBERTa-v3-base two hop heads','ListCE pointwise next-passage warm-up before SetCE','gold+addition+elimination+interchange+in-batch sets','recall-first precision-second ordering','positive-all plus adjacent margin loss','paper set/ParaSet learning rates, margins and lambda','ParaSet one attention layer, no positions, cached K/V','beam2, max20, keep all depths, top80 rerank'],
  'explicit_deviations':[
   '2048 official training questions instead of all89947; one ListCE epoch, one SetCE epoch, five ParaSet epochs (epochs/batch unspecified in paper).',
   'Local10-paragraph distractor candidate pool, not paper global candidate pool selected at kb30/50; corpus scope unspecified in paper.',
   'ListCE warm-up uses sampled positive/negative prefixes, not claimed reproduction of Zhang full end-to-end beam training trajectories.',
   '512-token balanced passage allocation and query accumulation2/microbatch2/bf16+fp32 AdamW are explicit resource choices; paper does not specify lengths/batch.',
   'ParaSet heads8, FFN3072 and layernorm/residual details unspecified in paper; explicitly fixed here.',
   'Evaluation400 is a previously inspected official-dev subset, not an untouched final test.',
   'This stage evaluates retrieval only; paper frozen Qwen3-8B QA results not reproduced or replaced by weak reader scores.'
  ],'unknowns':['No verified author SetCE code/checkpoint found in paper/author/search references.','Original exact epoch counts, sampling counts, serialization, encoder length and corpus construction unavailable.'],
  'inputs':{'train_parquet':[{'name':f.name,'sha256':sha(f)} for f in sorted((P/'data').glob('train-*.parquet'))],
   'dev_sha256':sha(ROOT/'data/hotpotqa/hotpot_dev_distractor_v1.json'),'paper_html_sha256':sha(P/'reference/paper_v2.html') if (P/'reference/paper_v2.html').exists() else None},
  'information_gain':False,'tuning_on_evaluation':False})
 log(f'PREPARED train={C["train_limit"]} internal_dev=500 evaluation=400 paragraphs={len(docs)}')

def embed():
 records=read('records.json');docs=read('documents.json');tok=AutoTokenizer.from_pretrained(P/'models/contriever',local_files_only=True)
 model=AutoModel.from_pretrained(P/'models/contriever',local_files_only=True).float().to(DEVICE).eval()
 texts=[r['question'] for r in records]+[d['title']+' '+d['text'] for d in docs];out=[];truncated=0
 with torch.inference_mode():
  for start in range(0,len(texts),32):
   inp=tok(texts[start:start+32],padding=True,truncation=True,max_length=512,return_tensors='pt').to(DEVICE)
   with torch.autocast(device_type=DEVICE,dtype=torch.bfloat16,enabled=DEVICE=='cuda'):
    h=model(**inp).last_hidden_state.float();mask=inp['attention_mask'].unsqueeze(-1);v=(h*mask).sum(1)/mask.sum(1).clamp_min(1)
   out.append(v.cpu().numpy())
   if start%1600==0:log(f'EMBED {start}/{len(texts)}')
 vectors=np.concatenate(out);assert np.isfinite(vectors).all();np.save(P/'query_embeddings.npy',vectors[:len(records)]);np.save(P/'doc_embeddings.npy',vectors[len(records):])
 # First-stage retrieval is answer/gold-free and fixed across models.
 ranking=[]
 for qi,r in enumerate(records):
  scores=vectors[len(records)+np.array(r['passages'])]@vectors[qi]
  ranking.append([r['passages'][i] for i in sorted(range(len(scores)),key=lambda i:(-float(scores[i]),i))])
 save('bi_rankings.json',ranking);log('EMBED completed; unnormalized Contriever mean dot product')

class Inputs:
 def __init__(self,records,docs):
  self.tok=AutoTokenizer.from_pretrained(P/'models/deberta',local_files_only=True,use_fast=False)
  self.q=[self.tok.encode(r['question'],add_special_tokens=False)[:128] for r in records]
  self.d=[self.tok.encode(d['title']+': '+d['text'],add_special_tokens=False) for d in docs]
  self.clipped=0;self.total=0
 def encode(self,qi,s):
  # Equal allocation ensures every selected passage contributes tokens; no unseen gold-based trimming.
  q=self.q[qi];room=C['max_tokens']-len(q)-2-len(s);allocation=max(1,room//max(1,len(s)))
  ids=[self.tok.cls_token_id]+q+[self.tok.sep_token_id]
  for i in s:ids+=self.d[i][:allocation]+[self.tok.sep_token_id]
  self.total+=1;self.clipped+=int(any(len(self.d[i])>allocation for i in s))
  assert len(ids)<=C['max_tokens']
  return {'input_ids':ids,'attention_mask':[1]*len(ids)}
 def batch(self,qi,ss):
  inp=self.tok.pad([self.encode(qi,s) for s in ss],padding=True,return_tensors='pt').to(DEVICE)
  return {'input_ids':inp['input_ids'],'attention_mask':inp['attention_mask'],
   'cardinality':torch.tensor([len(s) for s in ss],device=DEVICE)}

def scores(model,inputs,qi,sets,training=False):
 values=[]
 for start in range(0,len(sets),C['microbatch'] if training else 8):
  part=sets[start:start+(C['microbatch'] if training else 8)]
  with torch.autocast(device_type=DEVICE,dtype=torch.bfloat16,enabled=DEVICE=='cuda'):z=model(**inputs.batch(qi,part))
  values.append(z.float())
 return torch.cat(values)

def train_cross(mode):
 torch.manual_seed(C['seed'])
 records=read('records.json');docs=read('documents.json');inputs=Inputs(records,docs);trainids=[i for i,r in enumerate(records) if r['split']=='train']
 model=CrossEncoder(P/'models/deberta').to(DEVICE)
 if mode=='setce':model.load_state_dict(torch.load(P/'listce.pt',map_location=DEVICE,weights_only=True))
 model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
 opt=torch.optim.AdamW(model.parameters(),lr=C['set_lr'] if mode=='setce' else C['list_lr'],weight_decay=.01)
 epochs=C['set_epochs'] if mode=='setce' else C['list_epochs'];history=[];began=time.perf_counter();processed=0
 model.train();opt.zero_grad(set_to_none=True)
 for epoch in range(epochs):
  order=list(trainids);rng=random.Random(C['seed']+epoch);rng.shuffle(order);losses=[]
  for step,qi in enumerate(order):
   r=records[qi];gold=r['gold'];neg=[i for i in r['passages'] if i not in gold]
   if mode=='listce':
    # First-hop and prefix-conditioned labels; no answer-target supervision.
    prefix=(rng.choice(gold),);remaining=[i for i in gold if i not in prefix]
    singles=[(i,) for i in gold+rng.sample(neg,min(2,len(neg)))]
    extended=[prefix+(i,) for i in remaining+rng.sample(neg,min(3,len(neg)))];ss=singles+extended
    labels=[int(s[-1] in (gold if len(s)==1 else remaining)) for s in ss]
    z=scores(model,inputs,qi,ss,True);loss=F.cross_entropy(z,torch.tensor(labels,device=DEVICE))
   else:
    remote=records[order[(step+1)%len(order)]]['gold'];ss=construct_sets(gold,neg,[remote],rng,C['per_kind'])
    z=scores(model,inputs,qi,ss,True)[:,1];loss=compatibility_loss(z,ss,gold,C['set_margin'],C['adjacent_weight'])
   if not torch.isfinite(loss):raise RuntimeError(f'Non-finite {mode} loss at {qi}')
   (loss/C['query_accumulation']).backward();losses.append(float(loss.detach()));processed+=1
   if (step+1)%C['query_accumulation']==0 or step==len(order)-1:
    nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();opt.zero_grad(set_to_none=True)
   if step%100==0:
    elapsed=time.perf_counter()-began;remaining_q=epochs*len(order)-processed;eta=elapsed/max(1,processed)*remaining_q
    log(f'TRAIN {mode} epoch={epoch+1}/{epochs} query={step+1}/{len(order)} loss={losses[-1]:.5f} elapsed_min={elapsed/60:.1f} eta_min={eta/60:.1f}')
    status(mode,epoch=epoch+1,query=step+1,total=len(order),eta_minutes=eta/60)
  history.append({'epoch':epoch+1,'loss':mean(losses),'seconds':time.perf_counter()-began})
  torch.save(model.state_dict(),P/(mode+'.pt'))
  log(f'CHECKPOINT {mode} epoch={epoch+1} mean_loss={mean(losses):.5f}')
 save(mode+'_training.json',{'history':history,'train_questions':len(trainids),'encoder_parameters':sum(p.numel() for p in model.parameters()),
  'packed_inputs':inputs.total,'inputs_with_passage_clipping':inputs.clipped,'mode':mode,'setce_init':'listce.pt' if mode=='setce' else None})

def train_para():
 torch.manual_seed(C['seed'])
 records=read('records.json');q=np.load(P/'query_embeddings.npy');d=np.load(P/'doc_embeddings.npy');trainids=[i for i,r in enumerate(records) if r['split']=='train']
 model=ParaSet().to(DEVICE);opt=torch.optim.AdamW(model.parameters(),lr=C['para_lr'],weight_decay=.01);history=[]
 for epoch in range(C['para_epochs']):
  model.train();rng=random.Random(C['seed']+epoch);order=list(trainids);rng.shuffle(order);losses=[]
  for step,qi in enumerate(order):
   r=records[qi];remote=records[order[(step+1)%len(order)]]['gold'];sets=construct_sets(r['gold'],r['passages'],[remote],rng,C['per_kind'])
   ids=sorted(set(i for s in sets for i in s));lookup={v:k for k,v in enumerate(ids)};ss=[tuple(lookup[i] for i in s) for s in sets]
   z=model(torch.from_numpy(q[qi]).to(DEVICE),torch.from_numpy(d[ids]).to(DEVICE),ss)
   loss=compatibility_loss(z,sets,r['gold'],C['para_margin'],C['adjacent_weight'])
   if not torch.isfinite(loss):raise RuntimeError(f'Non-finite ParaSet loss at {qi}')
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();losses.append(float(loss.detach()))
   if step%500==0:log(f'TRAIN paraset epoch={epoch+1}/{C["para_epochs"]} query={step+1}/{len(order)} loss={losses[-1]:.5f}')
  history.append({'epoch':epoch+1,'loss':mean(losses)});torch.save(model.state_dict(),P/'paraset.pt')
 save('paraset_training.json',history)

def evaluate():
 records=read('records.json');docs=read('documents.json');inputs=Inputs(records,docs);ranking=read('bi_rankings.json');q=np.load(P/'query_embeddings.npy');d=np.load(P/'doc_embeddings.npy')
 para=ParaSet().to(DEVICE);para.load_state_dict(torch.load(P/'paraset.pt',map_location=DEVICE,weights_only=True));para.eval();proposals={};rows=[];pred=[]
 def emit(qi,mode,s,calls=0):
  # Selection has completed before label metrics are calculated.
  r=records[qi];row={'method':mode,'id':r['id'],'split':r['split'],**retrieval_metrics(s,r['gold']),'calls':calls,
   'paragraph_words':sum(len(docs[i]['text'].split()) for i in s)};rows.append(row);pred.append({'method':mode,'id':r['id'],'passages':s})
 evalids=[i for i,r in enumerate(records) if r['split']!='train']
 with torch.inference_mode():
  for qi in evalids:
   r=records[qi];ids=ranking[qi];cached=para.cache(torch.from_numpy(q[qi]).to(DEVICE),torch.from_numpy(d[ids]).to(DEVICE))
   def score(ss):return para.from_cache(cached,ss).cpu().tolist()
   best,cache=beam_search(len(ids),score,C['beam'],C['max_set_size'],C['proposals'])
   proposals[qi]=[[ids[i] for i in s] for s in best];emit(qi,'Bi_top5',ids[:5]);emit(qi,'ParaSet',proposals[qi][0],len(cache))
 save('proposals.json',{str(k):v for k,v in proposals.items()});del para;torch.cuda.empty_cache()
 for mode in ['listce','setce']:
  model=CrossEncoder(P/'models/deberta').to(DEVICE);model.load_state_dict(torch.load(P/(mode+'.pt'),map_location=DEVICE,weights_only=True));model.eval();began=time.perf_counter()
  with torch.inference_mode():
   for step,qi in enumerate(evalids):
    ids=ranking[qi]
    def score(ss):return scores(model,inputs,qi,[[ids[i] for i in s] for s in ss])[:,1].cpu().tolist()
    best,cache=beam_search(len(ids),score,C['beam'],C['max_set_size'],1)
    emit(qi,'ListCE' if mode=='listce' else 'SetCE',[ids[i] for i in best[0]],len(cache))
    if mode=='setce':
     ss=proposals[qi];v=scores(model,inputs,qi,ss)[:,1].cpu().tolist();winner=min(range(len(ss)),key=lambda j:(-v[j],len(ss[j]),ss[j]));emit(qi,'ParaSet_SetCE',ss[winner],len(ss))
    if step%50==0:log(f'EVAL {mode} query={step+1}/{len(evalids)} elapsed_min={(time.perf_counter()-began)/60:.1f}')
  del model;torch.cuda.empty_cache()
 save('per_question.json',rows);save('predictions.json',pred)
 save('input_audit.json',{'cross_inputs':inputs.total,'inputs_with_passage_clipping':inputs.clipped,'max_tokens':C['max_tokens'],
  'note':'Balanced per-passage clipping is explicit; retrieval metrics refer to selected paragraphs, not proof that all facts survive encoder clipping.'})
 summary=[]
 for split in ['internal_dev','evaluation']:
  for mode in sorted({r['method'] for r in rows}):
   rr=[r for r in rows if r['method']==mode and r['split']==split];summary.append({'split':split,'method':mode,'n':len(rr),**{k:mean(r[k] for r in rr) for k in ['precision','recall','perfect_recall','f1','documents','non_gold_documents','paragraph_words','calls']}})
 save('summary.json',summary)
 import csv
 with (P/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 report='HotpotQA paragraph retrieval baseline: local-scale paper-method implementation\n\nNo information gain. No sentence-level replacement. SetCE initialized from local ListCE checkpoint.\n'
 report+='This is not official-code/table reproduction. Read protocol.json for every known deviation. QA with paper Qwen3-8B is not included in this stage.\n\n'+json.dumps(summary,indent=2)
 (P/'report.txt').write_text(report,encoding='utf-8');log('RETRIEVAL REPORT saved')

def verify():
 records=read('records.json');rmap={r['id']:r for r in records};splits=read('splits.json')
 assert not set(splits['train'])&set(splits['internal_dev']);assert not set(splits['train'])&set(splits['evaluation'])
 rows=read('per_question.json');pred=read('predictions.json');lookup={(r['method'],r['id']):r for r in rows};assert len(rows)==len(pred)==4500
 for p in pred:
  r=rmap[p['id']];assert set(p['passages'])<=set(r['passages'])
  true=retrieval_metrics(p['passages'],r['gold']);row=lookup[p['method'],p['id']]
  for k,v in true.items():assert math.isclose(row[k],v,abs_tol=1e-12)
 assert not read('protocol.json')['information_gain']
 files=[P/n for n in ['core.py','pipeline.py','config.json','protocol.json','splits.json','paraset.pt','listce.pt','setce.pt','summary.csv','predictions.json']]
 save('manifest.json',{'artifacts':[{'file':f.name,'sha256':sha(f),'bytes':f.stat().st_size} for f in files]})
 log('VERIFY passed: official train/internal500 separated, five methods same paragraph candidates, 4500 predictions independently checked')

def main(stage):
 random.seed(C['seed']);np.random.seed(C['seed']);torch.manual_seed(C['seed'])
 log('PROFILE: local-scale paragraph retrieval baseline; 2048 official train / 500 internal dev / 400 inspected dev evaluation; no IG; no Qwen3-8B QA reproduction')
 stages=['prepare','embed','paraset','listce','setce','evaluate','verify'] if stage=='all' else [stage]
 functions={'prepare':prepare,'embed':embed,'paraset':train_para,'listce':lambda:train_cross('listce'),'setce':lambda:train_cross('setce'),'evaluate':evaluate,'verify':verify}
 timings={}
 try:
  for item in stages:
   status(item);start=time.perf_counter();log('STAGE START '+item);functions[item]();timings[item]=time.perf_counter()-start;save('stage_seconds.json',timings);log('STAGE DONE '+item)
  status(stage,'complete',seconds=timings);log('PIPELINE COMPLETE')
 except Exception as exc:
  status(item,'failed',error=str(exc));traceback.print_exc();raise
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'all')
