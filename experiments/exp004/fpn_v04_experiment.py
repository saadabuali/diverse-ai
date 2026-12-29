"""Harder subset sum benchmark. Linux, CPU PyTorch + NumPy. Uses V0.3 solver unchanged."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='1'
import json,csv,math,time,resource,multiprocessing as mp,traceback,random,argparse,platform
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import floating_phase_experiment as e
import fpn_v03_experiment as v3
import fpn_v02_experiment as v2
METHODS=['plain','noise','latent','phase','uniform','mitm','branch_bound']
TRAIN=.25; INFER=.010; EXTRA=64*1024**2; LIMIT=4096; BLOCK=128; NT=256; NV=24; NE=16; NS=32
clock=time.process_time_ns

def status():
 return {l.split(':')[0]:int(l.split(':')[1].split()[0])*1024 for l in Path('/proc/self/status').read_text().splitlines() if l.startswith(('VmSize:','VmRSS:','VmHWM:'))}

def sums(w):
 a=np.zeros(1<<len(w),dtype=np.int64)
 for i,v in enumerate(w): a[1<<i:1<<(i+1)]=a[:1<<i]+v
 return a

def halves(w,t):
 n=len(w)//2; a=sums(w[:n]); b=sums(w[n:]); order=np.argsort(b,kind='stable'); b=b[order]; need=t-a
 return n,order,np.searchsorted(b,need,'left'),np.searchsorted(b,need,'right')

def truth(w,t,rng=None):
 n,order,lo,hi=halves(w,t); counts=hi-lo; total=int(counts.sum())
 if rng is None:return total
 cs=np.cumsum(counts); ranks=rng.integers(total,size=NS); left=np.searchsorted(cs,ranks,'right'); prev=np.where(left>0,cs[np.maximum(left-1,0)],0); right=order[lo[left]+ranks-prev]; ids=left+(right<<n)
 return total,((ids[:,None]>>np.arange(len(w)))&1).astype(np.float32)

def dataset(d):
 start=clock(); rng=np.random.default_rng(420+d); maxw=int(2**d/(12*math.sqrt(d))); rows=[]; labels=[]; counts=[]; seen=set()
 for i in range(NT+NV+10*NE):
  while True:
   w=rng.integers(1,maxw+1,d,dtype=np.int64); b=rng.integers(0,2,d); t=int(w@b); key=tuple(w)+(t,)
   if key not in seen and 0<t<int(w.sum()):seen.add(key);break
  rows.append(np.r_[w,t]); r=truth(w,t,rng if i<NT else None)
  if i<NT:c,y=r;labels.append(y)
  else:c=r
  counts.append(c)
 raw=np.array(rows); x=torch.tensor(raw/np.array([maxw]*d+[maxw*d]),dtype=torch.float32)
 return raw,x,torch.tensor(np.array(labels)),np.array(counts),maxw,(clock()-start)/1e9

def train(kind,seed,x,y):
 torch.manual_seed(seed); model=e.Solver(kind); opt=torch.optim.Adam(model.parameters(),lr=.003); bg=torch.Generator().manual_seed(seed+10000); ng=torch.Generator().manual_seed(seed+20000); start=clock(); n=0
 while (clock()-start)/1e9<TRAIN:
  ix=torch.randint(len(x),(e.B,),generator=bg); l=model.decode(model.encode(x[ix]),e.K,1.,ng); lp=l@y[ix].transpose(1,2)-F.softplus(l).sum(-1,keepdim=True); loss=-(torch.logsumexp(lp,dim=1)-math.log(e.K)).mean()+.25*v2.entropy(l)
  opt.zero_grad(set_to_none=True);loss.backward();opt.step();n+=1
 return model.eval(),n,(clock()-start)/1e9

def verify(ids,w,t):
 ids=np.asarray(ids,dtype=np.int64).ravel(); return ids[(((ids[:,None]>>np.arange(len(w)))&1)@w)==t]

@torch.inference_mode()
def tune(model,x,raw,seed):
 start=clock(); scores=[]
 for s in ((0.,) if model.kind=='plain' else e.SCALES):
  solver=v3.Solver(model,s,'cached'); ng=torch.Generator().manual_seed(seed+30000);ug=torch.Generator().manual_seed(seed+30001);state=solver.prepare(x); ids=v3.candidates(solver,state,256,ng,ug,len(x)).numpy(); score=sum(len(np.unique(verify(a,r[:-1],r[-1]))) for a,r in zip(ids,raw));scores.append((score,s))
 return max(scores,key=lambda a:a[0])[1],scores,(clock()-start)/1e9

@torch.inference_mode()
def solve(method,model,scale,x,raw,seed):
 w,t=raw[:-1],int(raw[-1]);d=len(w);seen=set();attempts=valid=0;complete=False;start=clock();deadline=start+int(INFER*1e9)
 def commit(ids):
  nonlocal attempts,valid
  good=verify(ids,w,t);new=set(map(int,good));a=len(ids);v=len(good)
  if clock()>deadline:return False
  attempts+=a;valid+=v;seen.update(new);return True
 if method in METHODS[:5]:
  if method=='uniform':rng=np.random.default_rng(seed)
  else:
   ng=torch.Generator().manual_seed(seed);ug=torch.Generator().manual_seed(seed+1);solver=v3.Solver(model,scale,'cached');state=solver.prepare(x[None,:])
  while clock()<deadline and len(seen)<LIMIT:
   ids=rng.integers(0,1<<d,BLOCK,dtype=np.int64) if method=='uniform' else v3.candidates(solver,state,BLOCK,ng,ug,1).numpy().ravel()
   if not commit(ids):break
 elif method=='mitm':
  n,order,lo,hi=halves(w,t)
  if clock()<deadline:
   left=np.flatnonzero(hi>lo);batch=[];stop=False
   for a in left:
    for j in range(lo[a],hi[a]):
     batch.append(int(a+(order[j]<<n)))
     if len(batch)==BLOCK:
      if not commit(batch) or len(seen)>=LIMIT:stop=True;break
      batch=[]
    if stop or clock()>deadline:stop=True;break
   if not stop:complete=commit(batch) if batch else clock()<=deadline
 else:
  order=np.argsort(-w);sw=w[order].tolist();shifts=[1<<int(i) for i in order];suffix=[0]*(d+1);gcd=[0]*(d+1)
  for i in range(d-1,-1,-1):suffix[i]=suffix[i+1]+sw[i];gcd[i]=math.gcd(gcd[i+1],sw[i])
  stack=[(0,t,0)];batch=[];nodes=0;stopped=False
  while stack:
   i,r,code=stack.pop();nodes+=1
   if nodes%32==0 and clock()>deadline:stopped=True;break
   if r==0:
    # Immediately verify discovered candidates; do not lose small batches at deadline.
    if not commit([code]) or len(seen)>=LIMIT:stopped=True;break
    continue
   if i==d or r<0 or r>suffix[i] or r%gcd[i]:continue
   stack.append((i+1,r,code));stack.append((i+1,r-sw[i],code|shifts[i]))
  complete=not stopped and not stack and clock()<=deadline
 return dict(unique=min(LIMIT,len(seen)),attempts=attempts,valid=valid,complete=complete,cpu_ms=(clock()-start)/1e6)

def worker(conn,method,d,seed,data,cap):
 try:
  resource.setrlimit(resource.RLIMIT_AS,(cap,cap));before=status();raw,x,y,counts,maxw,prep=data;model=None;scale=steps=train_s=tune_s=params=0;scores=[]
  if method in METHODS[:4]:
   model,steps,train_s=train(method,seed,x[:NT],y);scale,scores,tune_s=tune(model,x[NT:NT+NV],raw[NT:NT+NV],seed);params=sum(p.numel() for p in model.parameters())
  at=status();start=NT+NV+seed*NE;records=[]
  for i in range(start,start+NE):
   r=solve(method,model,scale,x[i],raw[i],seed*100000+i+50000);r.update(seed=seed,d=d,method=method,problem=i,truth=int(counts[i]),scale=scale);records.append(r)
  after=status();conn.send(dict(records=records,meta=dict(seed=seed,d=d,method=method,params=params,steps=steps,train_s=train_s,tune_s=tune_s,tune_scores=scores,scale=scale,cap_bytes=cap,start_rss=before['VmRSS'],start_vms=before['VmSize'],train_hwm=at['VmHWM'],peak_rss=after['VmHWM'],end_vms=after['VmSize'],prep_s=prep)))
 except BaseException:conn.send(dict(error=traceback.format_exc(),method=method,d=d,seed=seed))
 finally:conn.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=10);p.add_argument('--out',default='fpn_v04_results.json');args=p.parse_args();out=Path(args.out)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);ctx=mp.get_context('fork');rows=[];meta=[];errors=[];datasets=[]
 model=e.Solver('plain');opt=torch.optim.Adam(model.parameters());model.decode(model.encode(torch.zeros(2,e.D+1)),2,0.,None).sum().backward();opt.step();del model,opt
 for d in [16,24,32]:
  e.D=d;e.POW=2**torch.arange(d);data=dataset(d);cap=status()['VmSize']+EXTRA;datasets.append(dict(d=d,maxw=data[4],prep_cpu_s=data[5],mean_test_truth=float(data[3][NT+NV:].mean()),min_test_truth=int(data[3][NT+NV:].min()),max_test_truth=int(data[3][NT+NV:].max()),cap_bytes=cap));print('DATA',datasets[-1],flush=True)
  for seed in range(args.seeds):
   order=METHODS.copy();random.Random(d*100+seed).shuffle(order)
   for method in order:
    rx,tx=ctx.Pipe(False);proc=ctx.Process(target=worker,args=(tx,method,d,seed,data,cap));proc.start();tx.close()
    try:result=rx.recv()
    except EOFError:result=dict(error='worker exited without result',method=method,d=d,seed=seed)
    proc.join();rx.close()
    if 'error' in result:errors.append(result);print('ERROR',result,flush=True)
    else:rows.extend(result['records']);meta.append(result['meta'])
   print('SEED',d,seed,{m:round(float(np.mean([r['unique'] for r in rows if r['d']==d and r['seed']==seed and r['method']==m])),3) for m in METHODS},flush=True)
   out.write_text(json.dumps(dict(config=dict(seeds=args.seeds,train_s=TRAIN,infer_s=INFER,memory_extra=EXTRA,output_limit=LIMIT,block=BLOCK,train=NT,val=NV,test_per_seed=NE,train_samples=NS,torch=torch.__version__,numpy=np.__version__,python=platform.python_version()),datasets=datasets,rows=rows,workers=meta,errors=errors),indent=2))
 for path,rr in [(out.with_suffix('.csv'),rows),(out.with_name('fpn_v04_workers.csv'),meta)]:
  with path.open('w',newline='') as f:wr=csv.DictWriter(f,fieldnames=list(rr[0]));wr.writeheader();wr.writerows(rr)
if __name__=='__main__':main()
