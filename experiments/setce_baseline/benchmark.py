import os,time,json
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
import torch
from core import CrossEncoder
P=Path(__file__).resolve().parent
torch.set_num_threads(4)
torch.manual_seed(20261212)
m=CrossEncoder(P/'models/deberta').cuda();m.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
opt=torch.optim.AdamW(m.parameters(),lr=5e-6,weight_decay=.01);rows=[]
for length,batch in [(256,1),(512,1),(512,2)]:
 torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
 try:
  for _ in range(2):
   opt.zero_grad(set_to_none=True);x=torch.randint(10,20000,(batch,length),device='cuda')
   with torch.autocast('cuda',dtype=torch.bfloat16):
    logits=m(input_ids=x,attention_mask=torch.ones_like(x),cardinality=torch.ones(batch,device='cuda',dtype=torch.long));loss=logits.float().square().mean()
   loss.backward();opt.step()
  torch.cuda.synchronize();row={'length':length,'batch':batch,'seconds_per_step':(time.perf_counter()-start)/2,'peak_gpu_MB':torch.cuda.max_memory_allocated()/1e6}
 except torch.cuda.OutOfMemoryError:
  row={'length':length,'batch':batch,'oom':True};opt.zero_grad(set_to_none=True);torch.cuda.empty_cache()
 rows.append(row);print(row,flush=True)
(P/'benchmark.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
