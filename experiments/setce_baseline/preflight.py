"""One disposable gradient step before the formal pipeline starts."""
import json,random,time
import numpy as np
import torch
from pipeline import P,read,Inputs,scores,C,DEVICE
from core import CrossEncoder,construct_sets,compatibility_loss
torch.manual_seed(C['seed']);records=read('records.json');docs=read('documents.json');inputs=Inputs(records,docs)
trainids=[i for i,r in enumerate(records) if r['split']=='train'];qi=trainids[0];r=records[qi]
assert len(trainids)==2048
ss=construct_sets(r['gold'],r['passages'],[records[trainids[1]]['gold']],random.Random(1),2)
m=CrossEncoder(P/'models/deberta').to(DEVICE);m.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
opt=torch.optim.AdamW(m.parameters(),lr=C['set_lr'],weight_decay=.01)
start=time.perf_counter();z=scores(m,inputs,qi,ss,True)[:,1];loss=compatibility_loss(z,ss,r['gold'],.5,.2)
assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
assert all(torch.isfinite(p).all() for p in m.parameters())
result={'sets_in_one_query':len(ss),'gradient_step_seconds':time.perf_counter()-start,'peak_gpu_MB':torch.cuda.max_memory_allocated()/1e6,'finite_parameters':True,'saved_training_checkpoint':False}
(P/'preflight.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(result,flush=True)
