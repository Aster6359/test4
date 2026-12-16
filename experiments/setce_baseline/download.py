"""Fetch pinned public reference inputs. No downloaded code is executed."""
import json,subprocess,concurrent.futures,hashlib,time,re
from pathlib import Path
P=Path(__file__).resolve().parent
def curl(url,path):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists() and path.stat().st_size>100:return
 part=path.with_name(path.name+'.part')
 url=url+('&' if '?' in url else '?')+'download=true'
 subprocess.run(['curl.exe','-L','--fail','--connect-timeout','20','--speed-time','30','--speed-limit','1024','--retry','3','--silent','--show-error',url,'-o',str(part)],check=True)
 part.replace(path);print(time.strftime('%H:%M:%S'),'downloaded',path.name,path.stat().st_size,flush=True)

def ranged(url,path):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 header=path.with_name(path.name+'.headers');probe=path.with_name(path.name+'.probe')
 subprocess.run(['curl.exe','-L','--fail','--connect-timeout','15','--max-time','45','--silent','--show-error','--range','0-0',url+'?download=true&range_probe=1','-D',str(header),'-o',str(probe)],check=True)
 totals=re.findall(r'content-range:\s*bytes\s+\d+-\d+/(\d+)',header.read_text(encoding='utf-8'),flags=re.I)
 if not totals:raise RuntimeError('Missing Content-Range for '+str(path))
 size=int(totals[-1])
 if path.exists() and path.stat().st_size==size:return
 chunkdir=path.parent/(path.name+'.chunks');chunkdir.mkdir(exist_ok=True);step=4*1024*1024
 def chunk(start):
  end=min(size,start+step)-1;dest=chunkdir/str(start)
  if dest.exists() and dest.stat().st_size==end-start+1:return dest
  subprocess.run(['curl.exe','-L','--fail','--connect-timeout','15','--max-time','90','--retry','3','--silent','--show-error','--range',f'{start}-{end}',url+f'?download=true&range_start={start}','-o',str(dest)],check=True)
  if dest.stat().st_size!=end-start+1:raise RuntimeError('Incorrect range length '+str(dest))
  return dest
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:chunks=list(pool.map(chunk,range(0,size,step)))
 assembled=path.with_name(path.name+'.assembled')
 with assembled.open('wb') as out:
  for part in chunks:
   with part.open('rb') as f:
    while block:=f.read(1024*1024):out.write(block)
 assert assembled.stat().st_size==size;assembled.replace(path)
 print(time.strftime('%H:%M:%S'),'downloaded ranges',path.name,size,flush=True)
def main():
 jobs=[];models=[]
 for name,repo,files in [
  ('deberta','microsoft/deberta-v3-base',['config.json','pytorch_model.bin','spm.model','tokenizer_config.json']),
  ('contriever','facebook/contriever',['config.json','pytorch_model.bin','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt'])]:
  api_path=P/'reference'/f'{name}_api.json'
  curl(f'https://huggingface.co/api/models/{repo}',api_path)
  r=json.loads(api_path.read_text(encoding='utf-8'));sha=r['sha'];models.append({'name':name,'repo':repo,'revision':sha})
  for f in files:jobs.append((f'https://huggingface.co/{repo}/resolve/{sha}/{f}',P/'models'/name/f))
 curl('https://huggingface.co/api/datasets/hotpotqa/hotpot_qa',P/'reference/hotpot_api.json')
 data=json.loads((P/'reference/hotpot_api.json').read_text(encoding='utf-8'));sha=data['sha']
 for f in ['train-00000-of-00002.parquet','train-00001-of-00002.parquet']:
  jobs.append((f'https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/{sha}/distractor/{f}',P/'data'/f))
 (P/'reference/download_sources.json').write_text(json.dumps({'models':models,'dataset':{'repo':'hotpotqa/hotpot_qa','revision':sha,'format':'official-config parquet distribution; not verified byte identity to original JSON'}},indent=2),encoding='utf-8')
 small=[j for j in jobs if j[1].suffix not in ['.bin','.parquet']]
 for job in small:curl(*job)
 for job in [j for j in jobs if j[1].suffix in ['.bin','.parquet']]:ranged(*job)
if __name__=='__main__':main()
