"""CGFN: learned priority of disjoint prefix branches with exact suffix completion.
Linux/WSL, torch/numpy. Reuses Experiment 004 datasets and exact solvers.
"""
import fpn_v04_experiment as old
import fpn_v04_classical_check as exact
import floating_phase_experiment as base
import numpy as np, torch, torch.nn.functional as F
import time, math, json, csv, random, resource, multiprocessing as mp, traceback, argparse
from pathlib import Path
from torch import nn
clock=time.process_time_ns
TRAIN=.25; INFER=.010; EXTRA=64*1024**2; LIMIT=4096; BLOCK=512
METHODS=['fixed','noise','phase','phase_off','analytic','random_order','branch_bound','mitm']
SCALES=(0.,.25,.5,1.,1.5,2.)
class Controller(nn.Module):
 def __init__(self,d,kind):
  super().__init__();self.kind=kind;self.a=nn.Linear(d+2,48);self.b=nn.Linear(48,48);self.c=nn.Linear(48,1)
 def encode(self,x):return F.relu(self.a(x))
 decode=base.Solver.decode

def prefix(w,t):
 d=len(w);p=min(6,d-12);order=np.argsort(-w,kind='stable');sw=w[order];r=t-old.sums(sw[:p]);rem=sw[p:];ok=(r>=0)&(r<=rem.sum());idx=np.flatnonzero(ok);r=r[idx]
 x=np.column_stack((np.broadcast_to(sw/max(1,sw[0]),(len(idx),d)),r/max(1,int(rem.sum())),np.full(len(idx),p/d))).astype(np.float32)
 return p,order,sw,idx,r,x

def labels(w,t,p,order,idx):
 n,R,lo,hi=old.halves(w,t);L=np.repeat(np.arange(len(lo)),hi-lo);right=np.concatenate([R[a:b] for a,b in zip(lo,hi) if a<b]);ids=L+(right<<n)
 codes=(((ids[:,None]>>order[:p])&1)*(1<<np.arange(p))).sum(1);cnt=np.bincount(codes,minlength=1<<p)[idx];return cnt

def prepare(data):
 raw,_,_,counts,_,_=data;start=clock();X=[];Y=[];val=[]
 for i,row in enumerate(raw[:old.NT+old.NV]):
  w,t=row[:-1],int(row[-1]);p,order,sw,idx,r,x=prefix(w,t);cnt=labels(w,t,p,order,idx);assert cnt.sum()==counts[i]
  if i<old.NT:X.append(x);Y.append(cnt>0)
  else:val.append((torch.tensor(x),cnt))
 return torch.tensor(np.concatenate(X)),torch.tensor(np.concatenate(Y),dtype=torch.float32),val,(clock()-start)/1e9

def train(d,kind,seed,X,Y):
 torch.manual_seed(seed);m=Controller(d,kind);opt=torch.optim.Adam(m.parameters(),lr=.003);bg=torch.Generator().manual_seed(seed+10000);ng=torch.Generator().manual_seed(seed+20000);start=clock();steps=0
 while (clock()-start)/1e9<TRAIN:
  ix=torch.randint(len(X),(64,),generator=bg);l=m.decode(m.encode(X[ix]),8,1.,ng).squeeze(-1);y=Y[ix,None];lp=-F.binary_cross_entropy_with_logits(l,y.expand_as(l),reduction='none');ent=(F.softplus(l)-l*l.sigmoid()).mean();loss=-(torch.logsumexp(lp,1)-math.log(8)).mean()+.25*ent
  opt.zero_grad(set_to_none=True);loss.backward();opt.step();steps+=1
 return m.eval(),steps,(clock()-start)/1e9

@torch.inference_mode()
def scores(m,x,scale,seed):
 h=m.encode(x);g=torch.Generator().manual_seed(seed)
 if m.kind=='plain' or scale==0:out=m.c(F.relu(m.b(h)))
 elif m.kind=='phase':
  th=torch.randn((),generator=g)*scale;jh=torch.stack((-h[...,1::2],h[...,::2]),-1).flatten(-2)
  out=m.c(F.relu(F.linear(h,m.b.weight)*th.cos()+F.linear(jh,m.b.weight)*th.sin()+m.b.bias))
 else:
  amp=math.sqrt(2*(-math.expm1(-scale*scale/2)));out=m.c(F.relu(m.b(h+amp*h.square().mean(-1,keepdim=True).sqrt()*torch.randn(h.shape,generator=g))))
 return out.squeeze(-1).numpy()

def tune(m,val,seed):
 start=clock();res=[]
 for scale in ((0.,) if m.kind=='plain' else SCALES):
  rr=[]
  for i,(x,cnt) in enumerate(val):
   discount=1/np.log2(2+np.arange(len(cnt)));best=discount@np.sort(cnt)[::-1]
   for j in range(3):
    z=scores(m,x,scale,seed+100*i+j);order=np.argsort(-z,kind='stable');rr.append(float(discount@cnt[order]/best))
  res.append((float(np.mean(rr)),scale))
 return max(res,key=lambda r:r[0])[1],res,(clock()-start)/1e9

def solve(method,m,scale,row,seed):
 start=clock();deadline=start+int(INFER*1e9);w,t=row[:-1],int(row[-1]);d=len(w);seen=set();checks=branches=nodes=0;complete=False;first_ms=None
 def commit(ids):
  nonlocal checks,first_ms
  a=np.asarray(ids,dtype=np.int64).ravel();good=old.verify(a,w,t);assert len(good)==len(a),'invalid candidate from exact engine';new=set(map(int,good));now=clock()
  if now>deadline:return False
  checks+=len(a);seen.update(new)
  if new and first_ms is None:first_ms=(now-start)/1e6
  return True
 if method=='mitm':
  ids=exact.optimized(w,t);complete=commit(ids)
 elif method=='branch_bound':
  order=np.argsort(-w,kind='stable');sw=w[order].tolist();shifts=[1<<int(i) for i in order];suffix=[0]*(d+1);gcd=[0]*(d+1)
  for i in range(d-1,-1,-1):suffix[i]=suffix[i+1]+sw[i];gcd[i]=math.gcd(gcd[i+1],sw[i])
  stack=[(0,t,0)];stop=False
  while stack:
   i,r,code=stack.pop();nodes+=1
   if nodes%32==0 and clock()>deadline:stop=True;break
   if r==0:
    if not commit([code]) or len(seen)>=LIMIT:stop=True;break
    continue
   if i==d or r<0 or r>suffix[i] or r%gcd[i]:continue
   stack.append((i+1,r,code));stack.append((i+1,r-sw[i],code|shifts[i]))
  complete=not stop and not stack and clock()<=deadline
 else:
  p,order,sw,idx,r,x=prefix(w,t);tail=12;mid=d-p-tail
  if method=='analytic':z=-(r-sw[p:].sum()/2)**2/max(1.,float((sw[p:].astype(float)**2).sum()))
  elif method=='random_order':z=np.random.default_rng(seed).random(len(idx))
  else:z=scores(m,torch.from_numpy(x),scale,seed)
  rank=np.argsort(-z,kind='stable');ms=old.sums(sw[p:p+mid]);ts=old.sums(sw[-tail:]);M=np.argsort(ms,kind='stable');ms=ms[M];R=np.argsort(ts,kind='stable');ts=ts[R];stop=False
  def translate(ids):return (((ids[:,None]>>np.arange(d))&1)*(1<<order)).sum(1)
  for j in rank:
   if clock()>deadline:stop=True;break
   branches+=1;res=int(r[j]);a=int(np.searchsorted(ms,res-int(ts[-1]),side='left'));b=int(np.searchsorted(ms,res,side='right'))
   for k in range(a,b,BLOCK):
    if clock()>deadline:stop=True;break
    end=min(b,k+BLOCK);need=res-ms[k:end];lo=np.searchsorted(ts,need,'left');match=(lo<len(ts))&(ts[np.minimum(lo,len(ts)-1)]==need);left=M[k:end][match];low=lo[match];hi=np.searchsorted(ts,need[match],'right');nodes+=end-k
    ids=np.array([int(idx[j])+(int(l)<<p)+(int(R[q])<<(p+mid)) for l,u,v in zip(left,low,hi) for q in range(u,v)],dtype=np.int64)
    if len(ids) and not commit(translate(ids)):stop=True;break
    if len(seen)>=LIMIT:stop=True;break
   if stop:break
  complete=not stop and clock()<=deadline
 return dict(unique=min(LIMIT,len(seen)),verified=checks,branches=branches,nodes=nodes,complete=complete,cpu_ms=(clock()-start)/1e6,first_ms=first_ms)

def worker(conn,method,d,seed,data,training,cap):
 try:
  resource.setrlimit(resource.RLIMIT_AS,(cap,cap));before=old.status();raw,_,_,counts,_,_=data;X,Y,val,_=training;m=None;steps=train_s=tune_s=params=0;scale=0.;tunes=[]
  if method in ['fixed','noise','phase']:
   m,steps,train_s=train(d,{'fixed':'plain','noise':'noise','phase':'phase'}[method],seed,X,Y);scale,tunes,tune_s=tune(m,val,seed+30000);params=sum(p.numel() for p in m.parameters())
  methods=[method,'phase_off'] if method=='phase' else [method];rows=[];meta=[];start=old.NT+old.NV+seed*old.NE
  for meth in methods:
   s=0. if meth=='phase_off' else scale;at=old.status()
   for i in range(start,start+old.NE):
    rec=solve(meth,m,s,raw[i],seed*100000+i+50000);assert rec['unique']<=counts[i];assert not rec['complete'] or rec['unique']==counts[i];rec.update(d=d,seed=seed,method=meth,problem=i,truth=int(counts[i]),scale=s);rows.append(rec)
   after=old.status();meta.append(dict(d=d,seed=seed,method=meth,params=params,steps=steps,train_s=train_s,tune_s=tune_s,scale=s,tune_scores=tunes,cap_bytes=cap,start_rss=before['VmRSS'],start_vms=before['VmSize'],pre_infer_rss=at['VmRSS'],peak_rss=after['VmHWM'],end_vms=after['VmSize'],shared_phase_training=meth=='phase_off'))
  conn.send(dict(rows=rows,meta=meta))
 except BaseException:conn.send(dict(error=traceback.format_exc(),method=method,d=d,seed=seed))
 finally:conn.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=10);p.add_argument('--out',default='fpn_v05_results.json');args=p.parse_args();out=Path(args.out)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);ctx=mp.get_context('fork');rows=[];meta=[];errors=[];datasets=[]
 m=Controller(16,'plain');o=torch.optim.Adam(m.parameters());m.decode(m.encode(torch.zeros(2,18)),2,0.,None).sum().backward();o.step();del m,o
 for d in [16,24,32]:
  data=old.dataset(d);training=prepare(data);cap=old.status()['VmSize']+EXTRA;datasets.append(dict(d=d,train_states=len(training[0]),positive_rate=float(training[1].mean()),data_cpu_s=data[5],label_cpu_s=training[3],cap_bytes=cap));print('DATA',datasets[-1],flush=True)
  for seed in range(args.seeds):
   order=[m for m in METHODS if m!='phase_off'];random.Random(d*100+seed).shuffle(order)
   for method in order:
    rx,tx=ctx.Pipe(False);proc=ctx.Process(target=worker,args=(tx,method,d,seed,data,training,cap));proc.start();tx.close()
    try:ret=rx.recv()
    except EOFError:ret=dict(error='worker exited',method=method,d=d,seed=seed)
    proc.join();rx.close()
    if 'error' in ret:errors.append(ret);print('ERROR',ret,flush=True)
    else:rows.extend(ret['rows']);meta.extend(ret['meta'])
   print('SEED',d,seed,{m:round(float(np.mean([r['unique'] for r in rows if r['d']==d and r['seed']==seed and r['method']==m])),3) for m in METHODS},flush=True)
   out.write_text(json.dumps(dict(config=dict(seeds=args.seeds,train_s=TRAIN,infer_s=INFER,extra_bytes=EXTRA,limit=LIMIT,block=BLOCK,train_problems=old.NT,val_problems=old.NV,test_per_seed=old.NE,torch=torch.__version__,numpy=np.__version__),datasets=datasets,rows=rows,workers=meta,errors=errors),indent=2))
 for path,rr in [(out.with_suffix('.csv'),rows),(out.with_name(out.stem+'_workers.csv'),meta)]:
  with path.open('w',newline='') as f:wr=csv.DictWriter(f,fieldnames=list(rr[0]));wr.writeheader();wr.writerows(rr)
if __name__=='__main__':main()
