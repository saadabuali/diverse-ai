import experiment15 as s
import screen_original as orig
import pandas as pd
import itertools, platform, json
from pathlib import Path
orig.Joint=s.Joint
# Single-process diagnostic (after main runs), fixed weights and equal candidate count.
rows=[]
for task in s.TASKS:
 x,y,xt,t,_=s.data(711,task)
 for k in ('dense_rms','pair_input_rms','triple_static_rms'):
  m=s.make(k,711);steps,ms,mem=s.train(m,x,y,711,k,250)
  if k!='triple_static_rms':
   dk='pair' if k=='dense_rms' else 'joint'
   for _ in range(3):s.decode(m,xt,t,dk);orig.decode(m,xt,t,dk)
   for rep in range(10):
    for name,fn in [('old',orig.decode),('new',s.decode)] if rep%2==0 else [('new',s.decode),('old',orig.decode)]:
     r=fn(m,xt,t,dk,attempts=256);rows.append(dict(task=task,model=k,impl=name,rep=rep,**r))
 # actual pair and triple zero coupling NLL equivalence already verified.
pd.DataFrame(rows).to_csv('xor_diagnostic.csv',index=False)
# Fresh seed classical exact route solving; true cost function known to solver.
cl=[]
for seed in range(711,721):
 _,_,xt,yt=s.e.route_data(seed)
 for _ in range(2):s.e.classical(xt,yt,budget=8)
 for j in range(5):cl.append(dict(seed=seed,rep=j,**s.e.classical(xt,yt,budget=8)))
pd.DataFrame(cl).to_csv('classical_routes.csv',index=False)
# Dataset construction lookup diagnostics: stored output IDs only; count unavailable
# reference patterns that cannot possibly be returned by a train-only lookup.
refs=[]
for seed in range(711,721):
 x,y,xt,t,lookup=s.digits(seed);hits=sum(int((a[:,None]==b[None,:]).any(0).sum()) for a,b in zip(lookup,t))
 refs.append(dict(seed=seed,contexts=len(xt),train_images=len(x),reference_count=int((t>=0).sum()),lookup_reference_hits=hits,lookup_id_bytes=sum(a.numel()*a.element_size() for a in lookup)))
pd.DataFrame(refs).to_csv('digits_reference_stats.csv',index=False)
print('diagnostics complete')
