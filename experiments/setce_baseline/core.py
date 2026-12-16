"""Paper-v2 method components; no information-gain or sufficiency loss."""
import itertools,random,math
from fractions import Fraction
import torch
from torch import nn
import torch.nn.functional as F

def quality(s,gold):
 s=set(s);gold=set(gold);hits=len(s&gold)
 return Fraction(hits,len(gold)),Fraction(hits,max(1,len(s)))

def construct_sets(gold,distractors,inbatch,rng,per_kind=2):
 gold=tuple(sorted(set(gold)));negative=sorted(set(distractors)-set(gold));sets={gold}
 assert gold
 if negative:
  for d in rng.sample(negative,min(per_kind,len(negative))):sets.add(tuple(sorted(gold+(d,))))
 if len(gold)>1:
  options=[s for k in range(1,len(gold)) for s in itertools.combinations(gold,k)]
  sets.update(rng.sample(options,min(per_kind,len(options))))
 for _ in range(per_kind):
  if negative:
   remove=rng.choice(gold);sets.add(tuple(sorted(set(gold)-{remove}|{rng.choice(negative)})))
 # In-batch gold sets and random subsets are actual passage IDs, not assumed negative labels.
 for remote in inbatch:
  remote=tuple(sorted(set(remote)))
  if remote:sets.add(remote)
  if len(remote)>1:sets.add(tuple(sorted(rng.sample(remote,rng.randint(1,len(remote))))))
 return [gold]+sorted(sets-{gold},key=lambda s:(-quality(s,gold)[0],-quality(s,gold)[1],s))

def ranking_pairs(sets,gold):
 g=tuple(sorted(set(gold)));index=sets.index(g)
 pos=[(index,i) for i in range(len(sets)) if i!=index]
 groups={}
 for i,s in enumerate(sets):groups.setdefault(quality(s,gold),[]).append(i)
 levels=sorted(groups,reverse=True);fine=[]
 for high,low in zip(levels,levels[1:]):fine.extend(itertools.product(groups[high],groups[low]))
 return pos,fine

def compatibility_loss(scores,sets,gold,margin,adjacent_weight=.2):
 pos,fine=ranking_pairs(sets,gold)
 def term(pairs):
  if not pairs:return scores.sum()*0
  high,low=zip(*pairs)
  return F.relu(margin-scores[list(high)]+scores[list(low)]).sum()
 return term(pos)+adjacent_weight*term(fine)

def beam_search(n,score,beam=2,max_size=20,top_sets=80):
 """Scores sets globally; retains all depths, without a gold-dependent hop count."""
 cache={};front=[(i,) for i in range(n)]
 for depth in range(1,min(n,max_size)+1):
  new=[s for s in front if s not in cache]
  if new:cache.update(zip(new,score(new)))
  if not front:break
  best=sorted(front,key=lambda s:(-cache[s],len(s),s))[:beam]
  front=sorted({tuple(sorted(s+(i,))) for s in best for i in range(n) if i not in s})
 return sorted(cache,key=lambda s:(-cache[s],len(s),s))[:top_sets],cache

class ParaSet(nn.Module):
 """CLS-only evaluation of one attention layer, with reusable K/V cache.
 No passage positions, fixed query vector is included as a separate element.
 Head count/dropout/FFN width are explicitly implementation choices (paper unspecified).
 """
 def __init__(self,d=768,heads=8):
  super().__init__();self.d=d;self.heads=heads;self.dk=d//heads
  self.cls=nn.Parameter(torch.zeros(1,d));nn.init.normal_(self.cls,std=.02)
  self.q=nn.Linear(d,d);self.k=nn.Linear(d,d);self.v=nn.Linear(d,d);self.out=nn.Linear(d,d)
  self.norm=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d));self.norm2=nn.LayerNorm(d)
  self.score=nn.Linear(d,1,bias=False)
 def cache(self,query,documents):
  x=torch.cat([self.cls,query[None],documents],0)
  q=self.q(self.cls).view(self.heads,self.dk)
  k=self.k(x).view(len(x),self.heads,self.dk)
  v=self.v(x).view(len(x),self.heads,self.dk)
  e=(k*q[None]).sum(-1)/math.sqrt(self.dk)
  return e,v
 def from_cache(self,cached,sets):
  e,v=cached;width=max(map(len,sets))+2
  ids=torch.zeros(len(sets),width,dtype=torch.long,device=e.device);mask=torch.zeros(len(sets),width,dtype=torch.bool,device=e.device)
  for j,s in enumerate(sets):
   row=[0,1]+[i+2 for i in s];ids[j,:len(row)]=torch.tensor(row,device=e.device);mask[j,:len(row)]=True
  weights=e[ids].masked_fill(~mask[:,:,None],float('-inf')).softmax(1)
  z=(weights[:,:,:,None]*v[ids]).sum(1).reshape(len(sets),self.d)
  h=self.norm(self.cls+self.out(z));h=self.norm2(h+self.ff(h))
  return self.score(h).squeeze(-1)
 def forward(self,query,documents,sets):return self.from_cache(self.cache(query,documents),sets)

class CrossEncoder(nn.Module):
 """Same DeBERTa encoder/two hop-classification heads for ListCE and SetCE.
 Warm-up follows pointwise next-passage supervision. Set adaptation changes loss only.
 """
 def __init__(self,path):
  super().__init__()
  from transformers import AutoModel
  # Released weights are fp16; AdamW needs fp32 parameters/state with bf16 autocast.
  self.encoder=AutoModel.from_pretrained(path,local_files_only=True).float()
  d=self.encoder.config.hidden_size;self.first=nn.Linear(d,2);self.later=nn.Linear(d,2)
 def forward(self,input_ids,attention_mask,cardinality,**kwargs):
  h=self.encoder(input_ids=input_ids,attention_mask=attention_mask,**kwargs).last_hidden_state[:,0]
  first=self.first(h);later=self.later(h)
  return torch.where(cardinality[:,None]==1,first,later)

def retrieval_metrics(selected,gold):
 s=set(selected);g=set(gold);hit=len(s&g);p=hit/max(1,len(s));r=hit/len(g)
 return {'precision':p,'recall':r,'perfect_recall':int(g<=s),'f1':2*p*r/(p+r) if p+r else 0,'documents':len(s),'non_gold_documents':len(s-g)}
