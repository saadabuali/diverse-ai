"""Residual memory experiment, reusing V05 exact search and V06 process harness."""
import fpn_v06_experiment as v6
from fpn_v06_experiment import *
from scipy.special import expit
BINS=8; PRIOR=4.
METHODS=['fixed','noise','duplicate_reject','weighted_norepeat','rsn','analytic','analytic_rsn','random_order','branch_bound','mitm']
class ResidualMemory:
 def __init__(self,r,z):
  self.bin=np.empty(len(r),dtype=np.int64)
  for i,g in enumerate(np.array_split(np.argsort(r,kind='stable'),BINS)):self.bin[g]=i
  self.prior=np.clip(np.array([expit(z[self.bin==i]).mean() if np.any(self.bin==i) else .5 for i in range(BINS)]),.001,.999)
  self.trials=np.zeros(BINS,dtype=np.uint8);self.hits=np.zeros(BINS,dtype=np.uint8);self.mask=0;self.updates=0
 def pick(self,z):
  p=(PRIOR*self.prior+self.hits)/(PRIOR+self.trials)
  corr=np.log(p/(1-p))-np.log(self.prior/(1-self.prior))
  rank=np.argsort(-(z+corr[self.bin]),kind='stable')
  return next(int(j) for j in rank if not ((self.mask>>int(j))&1))
 def update(self,j,n):
  assert not ((self.mask>>j)&1);self.mask|=1<<j;b=self.bin[j];self.trials[b]+=1;self.hits[b]+=int(n>0);self.updates+=1

# Reuse V05 exact engine, changing only ranking, output duplicate telemetry, and scheduling.
src=inspect.getsource(v5.solve)
src=src.replace('complete=False;first_ms=None','complete=False;first_ms=None;repeat=dups=0;mem=None;observed=0')
src=src.replace('nonlocal checks,first_ms','nonlocal checks,first_ms,dups').replace('checks+=len(a);seen.update(new)','checks+=len(a);dups+=len(a)-len(new-seen);seen.update(new)')
src=src.replace("if method=='analytic':", "if method in ('analytic','analytic_rsn'):")
src=src.replace('  for j in rank:', '''  rng=np.random.default_rng(seed)
  if method in ('rsn','analytic_rsn'):mem=ResidualMemory(r,z)
  if method=='duplicate_reject':
   prob=np.exp(z-z.max());prob/=prob.sum();cdf=np.cumsum(prob);cdf[-1]=1.
  elif method=='weighted_norepeat':rank=np.argsort(-(z+rng.gumbel(size=len(z))),kind='stable')
  def next_branches():
   nonlocal observed,repeat
   cursor=0
   while method=='duplicate_reject' or cursor<len(idx):
    if clock()>deadline:return
    if method=='duplicate_reject':j=int(np.searchsorted(cdf,rng.random(),side='right'))
    elif mem is not None:j=mem.pick(z)
    else:j=int(rank[cursor])
    cursor+=1;repeat+=int(bool((observed>>j)&1));before=len(seen)
    yield j
    observed|=1<<j
    if mem is not None:mem.update(j,len(seen)-before)
  for j in next_branches():''')
src=src.replace('complete=not stop and clock()<=deadline','complete=not stop and clock()<=deadline and method!=\'duplicate_reject\'')
src=src.replace('first_ms=first_ms)', 'first_ms=first_ms,repeated_branches=repeat,duplicate_outputs=dups,updates=mem.updates if mem is not None else 0,history_bytes=24 if mem is not None else 0)')
exec(src,globals())

def eval_worker(conn,method,d,seed,data,trained,cap):
 try:
  resource.setrlimit(resource.RLIMIT_AS,(cap,cap));before=old.status();raw,_,_,counts,_,_=data;m=None;scale=0.;params=0
  if trained is not None:
   m=v5.Controller(d,'noise' if method=='noise' else 'plain');m.load_state_dict({k:torch.from_numpy(v) for k,v in trained['state'].items()});m.eval();scale=trained['scale'];params=trained['params']
  rows=[];start=old.NT+old.NV+seed*old.NE
  for i in range(start,start+old.NE):
   rec=solve(method,m,scale,raw[i],seed*100000+i+50000);assert rec['unique']<=counts[i];assert not rec['complete'] or rec['unique']==counts[i];rec.update(d=d,seed=seed,method=method,problem=i,truth=int(counts[i]));rows.append(rec)
  after=old.status();meta=dict(d=d,seed=seed,method=method,params=params,scale=scale,steps=trained['steps'] if trained else 0,train_s=trained['train_s'] if trained else 0,tune_s=trained['tune_s'] if trained else 0,cap_bytes=cap,start_rss=before['VmRSS'],peak_rss=after['VmHWM'],end_vms=after['VmSize']);conn.send(dict(rows=rows,meta=meta))
 except BaseException:conn.send(dict(error=traceback.format_exc(),method=method,d=d,seed=seed))
 finally:conn.close()

src=inspect.getsource(v6.main).replace("default='fpn_v06_results.json'","default='rsn_v07_results.json'").replace("['plain','noise','phase']","['plain','noise']").replace("kind='plain' if method=='fixed' else 'noise' if method=='noise' else 'phase' if method in DYNAMIC or method=='phase_tuned' else None","kind='plain' if method in ('fixed','duplicate_reject','weighted_norepeat','rsn') else 'noise' if method=='noise' else None").replace('phase_batch=BATCH,sigma=SIGMA,eta=ETA,baseline_rate=RATE','bins=BINS,prior=PRIOR')
exec(src,globals())
if __name__=='__main__':main()
