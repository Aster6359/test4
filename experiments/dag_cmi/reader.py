from model import P,D,read,np
from prepare import MODEL,DATA,prompt
from evaluate import ans_metrics
import torch,json
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
torch.manual_seed(42)
torch.set_num_threads(4)
pred=read(P/'predictions.json')
texts={}
for r in pred:
    for name in ('DAG','Independent'):
        s=r['selected'][name]
        text=prompt(r['question'],[r['nodes'][i] for i in s])
        texts.setdefault(text,[]).append((r['id'],name))
tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
model=AutoModelForSeq2SeqLM.from_pretrained(MODEL,local_files_only=True).to('cuda').eval()
out={r['id']:{} for r in pred}
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    for i in range(0,len(texts),20):
        batch=list(texts)[i:i+20]
        inp=tok(batch,padding=True,truncation=False,return_tensors='pt').to('cuda')
        assert inp.input_ids.shape[1]<=256
        y=model.generate(**inp,max_new_tokens=32,num_beams=1,do_sample=False)
        for text,ans in zip(batch,tok.batch_decode(y,skip_special_tokens=True)):
            for q,m in texts[text]:out[q][m]=ans
gold={r['_id']:r['answer'] for r in read(DATA)}
res={}
for name in ('DAG','Independent'):
    em,f1=np.mean([ans_metrics(v[name],gold[q]) for q,v in out.items()],axis=0)
    res[name]=dict(em=float(em),f1=float(f1))
print(res)
for name,obj in [('answers',out),('qa_summary',res)]:
    (P/(name+'.json')).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
