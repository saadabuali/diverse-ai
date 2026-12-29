"""Inference-only factorization. Run with prior two experiment scripts alongside."""
import argparse,csv,json,math,statistics,time,random,platform,gzip,tempfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import floating_phase_experiment as e
import fpn_v02_experiment as v2
KINDS=['plain','noise','phase','latent']
METHODS=[(k,i) for k in KINDS for i in ['legacy','cached']]+[('uniform','cached')]
class Solver:
    def __init__(self,m,s,impl): self.m=m; self.s=s; self.impl=impl
    def prepare(self,x):
        m=self.m; h=m.encode(x); s=self.s
        if self.impl=='legacy': return ('legacy',h)
        if s==0 or m.kind=='plain': return ('zero',m.c(F.relu(m.b(h))))
        if m.kind=='phase':
            jh=torch.stack((-h[...,1::2],h[...,::2]),-1).flatten(-2)
            return ('phase',F.linear(h,m.b.weight),F.linear(jh,m.b.weight))
        if m.kind=='latent':
            amp=math.sqrt(2*(-math.expm1(-s*s/2))); signs=torch.ones(e.H); signs[1::2]=-1
            return ('latent',m.b(h),amp*h.square().mean(-1,keepdim=True).sqrt()*F.linear(signs,m.b.weight))
        return ('legacy',h)
    def decode(self,state,k,g):
        m=self.m; typ=state[0]
        if typ=='legacy': return m.decode(state[1],k,self.s,g)
        if typ=='zero': return state[1][:,None,:].expand(-1,k,-1)
        u,v=state[1:]; z=torch.randn(len(u),k,1,generator=g)
        if typ=='phase':
            theta=z*self.s; q=u[:,None,:]*theta.cos()+v[:,None,:]*theta.sin()+m.b.bias
        else: q=u[:,None,:]+v[:,None,:]*z
        return m.c(F.relu(q))
@torch.inference_mode()
def candidates(solver,state,k,ng,ug,n,threshold=False):
    if solver is None: return torch.randint(256,(n,k),generator=ug)
    l=solver.decode(state,k,ng); bits=l>=0 if threshold else torch.rand(l.shape,generator=ug)<l.sigmoid()
    return (bits*e.POW).sum(-1)
@torch.inference_mode()
def proposals(solver,x,attempts,seed,threshold=False):
    ng=torch.Generator().manual_seed(seed); ug=torch.Generator().manual_seed(seed+1); state=solver.prepare(x) if solver else None
    return torch.cat([candidates(solver,state,min(e.CHUNK,attempts-j),ng,ug,len(x),threshold) for j in range(0,attempts,e.CHUNK)],1)
@torch.inference_mode()
def timing(solver,data,seed):
    x,m=data; ts=[]
    for i in range(11):
        t=time.process_time_ns(); e.measure(proposals(solver,x,32,seed+i),m); dt=(time.process_time_ns()-t)/1e9
        if i>=2: ts.append(dt)
    return statistics.median(ts)
@torch.inference_mode()
def deadline(solver,data,seed,budget):
    x,m=data; t=time.process_time_ns(); ng=torch.Generator().manual_seed(seed); ug=torch.Generator().manual_seed(seed+1)
    state=solver.prepare(x) if solver else None; seen=torch.zeros_like(m); valid=0; count=0
    while True:
        ids=candidates(solver,state,e.CHUNK,ng,ug,len(x)); good=m.gather(1,ids); block=torch.zeros_like(m); block.scatter_(1,ids,True)
        newseen=seen|block; newvalid=valid+int(good.sum()); elapsed=(time.process_time_ns()-t)/1e9
        if elapsed>budget: break
        seen=newseen; valid=newvalid; count+=e.CHUNK
    u=(seen&m).sum(-1).float()
    return dict(coverage=(u/m.sum(-1)).mean().item(),unique=u.mean().item(),valid=valid/max(1,count*len(x)),attempts=count,elapsed_s=elapsed)
@torch.inference_mode()
def equivalence(model,x,seed):
    rows=[]
    for scale in e.SCALES:
        a,b=Solver(model,scale,'legacy'),Solver(model,scale,'cached'); g=lambda:torch.Generator().manual_seed(seed)
        l=a.decode(a.prepare(x),32,g()); r=b.decode(b.prepare(x),32,g()); diff=(l-r).abs()
        rows.append(dict(scale=scale,max_logit_error=diff.max().item(),mean_logit_error=diff.mean().item(),close=torch.allclose(l,r,atol=2e-6,rtol=1e-5),sampled_differences=int((proposals(a,x,32,seed)!=proposals(b,x,32,seed)).sum()),threshold_differences=int((proposals(a,x,32,seed,True)!=proposals(b,x,32,seed,True)).sum())))
    return rows
def memory(solver,data,seed):
    from torch.profiler import profile,ProfilerActivity
    x,m=data
    with profile(activities=[ProfilerActivity.CPU],profile_memory=True,record_shapes=True,with_stack=True) as p: e.measure(proposals(solver,x,32,seed),m)
    with tempfile.TemporaryDirectory() as td:
        path=td+'/mem.raw.json.gz'; p.export_memory_timeline(path,device='cpu')
        with gzip.open(path,'rt') as f: events=json.load(f)
    pre=sum(a[2] for a in events if a[1]==1); live=pre; peak=live
    for _,action,nbytes,_ in events:
        if action!=1: live+=nbytes; peak=max(peak,live)
    return peak-pre
def main():
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,default=10); p.add_argument('--steps',type=int,default=200); p.add_argument('--out',default='fpn_v03_results.json'); args=p.parse_args()
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    train,val,test=e.dataset(); x,m=test; rows=[]; eq=[]; mem={}; out=Path(args.out)
    v2.train('noise',999,train,3,.25)
    for seed in range(args.seeds):
        train_budget=None; infer_budget=None
        for regime in ['fixed_steps','matched_train_cpu']:
            models={}; records={}; solvers={}
            for kind in KINDS[seed%4:]+KINDS[:seed%4]:
                model,t,n=v2.train(kind,seed,train,args.steps,.25,budget=train_budget if regime=='matched_train_cpu' else None); scale=e.tune(model,val,seed+30000); models[kind]=(model,t,n,scale)
                if kind in ('phase','latent'): eq.extend(dict(seed=seed,regime=regime,kind=kind,**r) for r in equivalence(model,x,seed+40000))
            keys=METHODS.copy(); random.Random(seed+100*(regime=='matched_train_cpu')).shuffle(keys)
            for kind,impl in keys:
                if kind=='uniform': solver=None; t=0.; n=0; scale=0.; params=0
                else:
                    model,t,n,scale=models[kind]; solver=Solver(model,scale,impl); params=sum(p.numel() for p in model.parameters())
                solvers[kind,impl]=solver; r=e.measure(proposals(solver,x,32,seed+40000),m)
                r.update(kind=kind,impl=impl,seed=seed,regime=regime,scale=scale,train_cpu_s=t,steps=n,params=params,inference_cpu_s=timing(solver,test,seed+50000)); records[kind,impl]=r
            if regime=='fixed_steps': train_budget=models['noise'][1]; infer_budget=4*records['noise','legacy']['inference_cpu_s']
            samples={key:[] for key in keys}
            for i in range(7):
                order=keys.copy(); random.Random(seed*100+i).shuffle(order)
                for key in order: samples[key].append(deadline(solvers[key],test,seed+60000+100*i,infer_budget))
            for key,r in records.items():
                r.update(budget_s=infer_budget,train_budget_s=train_budget,**{'budget_'+k:float(np.mean([d[k] for d in samples[key]])) for k in samples[key][0]}); r['deadline_runs']=samples[key]; rows.append(r)
            if regime=='fixed_steps' and seed==0:
                for kind,impl in METHODS:
                    if kind=='uniform': continue
                    model,_,_,scale=models[kind]
                    for s in set([scale,.5]): mem[f'{kind}/{impl}/{s}']=memory(Solver(model,s,impl),test,seed+40000)
            print(seed,regime,' '.join(f'{k}/{i}:{records[k,i]["budget_coverage"]:.3f}' for k,i in METHODS),flush=True)
            out.write_text(json.dumps(dict(config=vars(args),torch=torch.__version__,python=platform.python_version(),rows=rows,equivalence=eq,memory=mem),indent=2))
    fields=sorted(set().union(*(r.keys() for r in rows))-{'deadline_runs'})
    with out.with_suffix('.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    for regime in ['fixed_steps','matched_train_cpu']:
        for k,i in METHODS:
            rr=[r for r in rows if r['regime']==regime and r['kind']==k and r['impl']==i]
            print(regime,k,i,{s:round(statistics.mean(r[s] for r in rr),6) for s in ['coverage','unique','valid','train_cpu_s','steps','inference_cpu_s','budget_coverage','budget_unique','budget_attempts','budget_s','budget_elapsed_s']},flush=True)
    print('equivalence', {k:{'max_error':max(r['max_logit_error'] for r in eq if r['kind']==k),'all_close':all(r['close'] for r in eq if r['kind']==k),'sampled_differences':sum(r['sampled_differences'] for r in eq if r['kind']==k),'threshold_differences':sum(r['threshold_differences'] for r in eq if r['kind']==k)} for k in ['phase','latent']},flush=True)
    print('memory',mem,flush=True)
if __name__=='__main__': main()
