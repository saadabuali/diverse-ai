"""Adaptive phase schedule; V05 engine, data and training reused. Linux/WSL."""
import fpn_v05_experiment as v5
from fpn_v05_experiment import *
import inspect
from statistics import NormalDist
DYNAMIC=['phase_static','phase_zero','iid','structured','adaptive']
METHODS=['fixed','noise','phase_tuned','analytic','random_order','branch_bound','mitm']+DYNAMIC
BATCH=4; SIGMA=1.; ETA=.5; RATE=.2; GOLD=(math.sqrt(5)-1)/2
class Schedule:
 def __init__(self,m,x,seed,method):
  self.method=method;self.rng=np.random.default_rng(seed);self.init=float(self.rng.random());self.nd=NormalDist();self.mu=0.;self.baseline=.25;self.rounds=self.updates=0;self.move=0.;self.last=None
  with torch.inference_mode():
   h=m.encode(torch.from_numpy(x));jh=torch.stack((-h[...,1::2],h[...,::2]),-1).flatten(-2);self.u=F.linear(h,m.b.weight).numpy();self.v=F.linear(jh,m.b.weight).numpy();self.b=m.b.bias.detach().numpy();self.c=m.c.weight.detach().numpy().ravel()
 def quantile(self,z):return self.nd.inv_cdf(min(1-1e-12,max(1e-12,z)))
 def rank(self,avail):
  eps=self.quantile(self.init if self.rounds==0 else float(self.rng.random()));self.eps=eps
  if self.method=='phase_zero':theta=0.
  elif self.method=='phase_static':theta=self.quantile(self.init)
  elif self.method=='structured':theta=self.quantile((self.init+self.rounds*GOLD)%1)
  else:theta=self.mu+SIGMA*eps
  if self.last is not None:self.move+=abs(math.remainder(theta-self.last,2*math.pi))
  self.last=theta;self.rounds+=1
  z=np.maximum(self.u[avail]*math.cos(theta)+self.v[avail]*math.sin(theta)+self.b,0)@self.c
  return avail[np.argsort(-z,kind='stable')[:BATCH]]
 def feedback(self,count,done):
  if self.method=='adaptive':
   reward=min(1.,count/max(1,done));self.mu=math.remainder(self.mu+ETA*(reward-self.baseline)*self.eps/SIGMA,2*math.pi);self.baseline+=RATE*(reward-self.baseline);self.updates+=1
# Reuse exact V05 solver body; replace only branch scheduling and metadata.
src=inspect.getsource(v5.solve).replace('def solve(', 'def dynamic_solve(')
src=src.replace("  else:z=scores(m,torch.from_numpy(x),scale,seed)","  else:sched=Schedule(m,x,seed,method);z=np.zeros(len(idx))")
src=src.replace('  for j in rank:', '''  remaining=np.ones(len(idx),dtype=bool)
  def next_branches():
   while remaining.any():
    batch=sched.rank(np.flatnonzero(remaining));prior=len(seen)
    for j in batch:
     yield j
     remaining[j]=False
    sched.feedback(len(seen)-prior,len(batch))
  for j in next_branches():''')
src=src.replace('first_ms=first_ms)', 'first_ms=first_ms,rounds=sched.rounds,updates=sched.updates,phase_move=sched.move,final_mu=sched.mu)')
exec(src,globals())

def train_worker(conn,d,seed,kind,training,cap):
 try:
  resource.setrlimit(resource.RLIMIT_AS,(cap,cap));X,Y,val,_=training;m,steps,train_s=v5.train(d,kind,seed,X,Y);scale,tunes,tune_s=v5.tune(m,val,seed+30000)
  conn.send(dict(state={k:v.detach().numpy().copy() for k,v in m.state_dict().items()},steps=steps,train_s=train_s,tune_s=tune_s,scale=scale,params=sum(p.numel() for p in m.parameters())))
 except BaseException:conn.send(dict(error=traceback.format_exc()))
 finally:conn.close()

def eval_worker(conn,method,d,seed,data,trained,cap):
 try:
  resource.setrlimit(resource.RLIMIT_AS,(cap,cap));before=old.status();raw,_,_,counts,_,_=data;m=None;scale=0.;params=0
  if trained is not None:
   kind='plain' if method=='fixed' else 'noise' if method=='noise' else 'phase';m=v5.Controller(d,kind);m.load_state_dict({k:torch.from_numpy(v) for k,v in trained['state'].items()});m.eval();scale=trained['scale'];params=trained['params']
  rows=[];start=old.NT+old.NV+seed*old.NE
  for i in range(start,start+old.NE):
   ss=seed*100000+i+50000
   if method in DYNAMIC:rec=dynamic_solve(method,m,scale,raw[i],ss)
   else:rec=v5.solve('phase' if method=='phase_tuned' else method,m,scale,raw[i],ss);rec.update(rounds=0,updates=0,phase_move=0.,final_mu=0.)
   assert rec['unique']<=counts[i];assert not rec['complete'] or rec['unique']==counts[i];rec.update(d=d,seed=seed,method=method,problem=i,truth=int(counts[i]));rows.append(rec)
  after=old.status();meta=dict(d=d,seed=seed,method=method,params=params,scale=(0. if method=='phase_zero' else SIGMA if method in DYNAMIC else scale),steps=trained['steps'] if trained else 0,train_s=trained['train_s'] if trained else 0,tune_s=trained['tune_s'] if trained else 0,cap_bytes=cap,start_rss=before['VmRSS'],peak_rss=after['VmHWM'],end_vms=after['VmSize']);conn.send(dict(rows=rows,meta=meta))
 except BaseException:conn.send(dict(error=traceback.format_exc(),method=method,d=d,seed=seed))
 finally:conn.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=10);p.add_argument('--dims',nargs='+',type=int,default=[16,24,32]);p.add_argument('--out',default='fpn_v06_results.json');args=p.parse_args();out=Path(args.out)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);ctx=mp.get_context('fork');rows=[];meta=[];errors=[];datasets=[];trains=[]
 m=v5.Controller(16,'plain');o=torch.optim.Adam(m.parameters());m.decode(m.encode(torch.zeros(2,18)),2,0.,None).sum().backward();o.step();del m,o
 def call(fn,*a):
  rx,tx=ctx.Pipe(False);proc=ctx.Process(target=fn,args=(tx,*a));proc.start();tx.close()
  try:ret=rx.recv()
  except EOFError:ret=dict(error='worker exited')
  proc.join();rx.close();return ret
 for d in args.dims:
  data=old.dataset(d);training=v5.prepare(data);cap=old.status()['VmSize']+EXTRA;datasets.append(dict(d=d,cap_bytes=cap,data_cpu_s=data[5],label_cpu_s=training[3]));print('DATA',datasets[-1],flush=True)
  for seed in range(args.seeds):
   trained={}
   for kind in ['plain','noise','phase']:
    tr=call(train_worker,d,seed,kind,training,cap)
    if 'error' in tr:raise RuntimeError(tr)
    trained[kind]=tr;trains.append(dict(d=d,seed=seed,kind=kind,**{k:v for k,v in tr.items() if k!='state'}))
   order=METHODS.copy();random.Random(d*100+seed).shuffle(order)
   for method in order:
    kind='plain' if method=='fixed' else 'noise' if method=='noise' else 'phase' if method in DYNAMIC or method=='phase_tuned' else None
    ret=call(eval_worker,method,d,seed,data,trained.get(kind),cap)
    if 'error' in ret:errors.append(ret);print('ERROR',ret,flush=True)
    else:rows.extend(ret['rows']);meta.append(ret['meta'])
   print('SEED',d,seed,{m:round(float(np.mean([r['unique'] for r in rows if r['d']==d and r['seed']==seed and r['method']==m])),3) for m in METHODS},flush=True)
   out.write_text(json.dumps(dict(config=dict(seeds=args.seeds,dims=args.dims,train_s=TRAIN,infer_s=INFER,extra_bytes=EXTRA,block=BLOCK,phase_batch=BATCH,sigma=SIGMA,eta=ETA,baseline_rate=RATE,torch=torch.__version__,numpy=np.__version__),datasets=datasets,rows=rows,workers=meta,trains=trains,errors=errors),indent=2))
 for path,rr in [(out.with_suffix('.csv'),rows),(out.with_name(out.stem+'_workers.csv'),meta)]:
  with path.open('w',newline='') as f:wr=csv.DictWriter(f,fieldnames=list(rr[0]));wr.writeheader();wr.writerows(rr)
if __name__=='__main__':main()
