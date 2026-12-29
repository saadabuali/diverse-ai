"""Round 1: independent shared phase rotations vs ordinary additive noise.
Run: python floating_phase_experiment.py --out results.json
Requires CPU PyTorch and NumPy. No external data or GPU.
"""
import argparse, csv, gzip, json, math, platform, statistics, tempfile, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

D=8; H=48; K=8; B=64; ATTEMPTS=32; CHUNK=8
SCALES=(0., .25, .5, 1., 1.5, 2.)
BITS=torch.tensor([[(i>>j)&1 for j in range(D)] for i in range(2**D)],dtype=torch.float32)
POW=2**torch.arange(D)

def dataset(seed=420):
    rng=np.random.default_rng(seed); seen=set(); rows=[]; masks=[]
    while len(rows)<1408:
        w=rng.integers(1,6,D); t=int(rng.integers(1,w.sum()))
        key=(*w,t)
        if key in seen: continue
        mask=(BITS.numpy()@w==t)
        if not 3<=mask.sum()<=35: continue
        seen.add(key); rows.append(np.r_[w,t]); masks.append(mask)
    raw=torch.tensor(np.array(rows),dtype=torch.float32)
    x=raw/torch.tensor([5.]*D+[40.]); m=torch.tensor(np.array(masks))
    return [(x[a:b],m[a:b]) for a,b in [(0,1024),(1024,1152),(1152,1408)]]

class Solver(nn.Module):
    def __init__(self, kind):
        super().__init__(); self.kind=kind
        self.a=nn.Linear(D+1,H); self.b=nn.Linear(H,H); self.c=nn.Linear(H,D)
    def encode(self,x): return F.relu(self.a(x))
    def decode(self,h,k,scale,g):
        n=h.shape[0]; h=h[:,None,:].expand(n,k,H)
        if scale==0 or self.kind=='plain': v=h
        elif self.kind=='phase':
            theta=torch.randn(n,k,1,generator=g)*scale
            c,s=theta.cos(),theta.sin(); a,b=h[...,::2],h[...,1::2]
            v=torch.stack((c*a-s*b,s*a+c*b),dim=-1).flatten(-2)
        else:
            # Equal expected squared relative perturbation for a Gaussian angle.
            amp=math.sqrt(2*(-math.expm1(-scale*scale/2)))
            rms=h[:,0,:].square().mean(-1,keepdim=True).sqrt().unsqueeze(1)
            if self.kind=='noise': v=h+amp*rms*torch.randn(n,k,H,generator=g)
            else:
                signs=torch.ones(H); signs[1::2]=-1
                v=h+amp*rms*torch.randn(n,k,1,generator=g)*signs
        return self.c(F.relu(self.b(v)))

def train(kind,seed,data,steps):
    torch.manual_seed(seed); model=Solver(kind); opt=torch.optim.Adam(model.parameters(),lr=.003)
    x,mask=data; batchg=torch.Generator().manual_seed(seed+10000); noiseg=torch.Generator().manual_seed(seed+20000)
    start=time.process_time()
    for _ in range(steps):
        ix=torch.randint(len(x),(B,),generator=batchg); target=mask[ix].float()
        logits=model.decode(model.encode(x[ix]),K,1.,noiseg)
        # Mixture of independent Bernoulli distributions, evaluated at every true solution.
        logp=logits@BITS.T-F.softplus(logits).sum(-1,keepdim=True)
        mix=torch.logsumexp(logp,dim=1)-math.log(K)
        loss=-(mix*target).sum(-1).div(target.sum(-1)).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return model.eval(),time.process_time()-start

def measure(ids,mask):
    correct=mask.gather(1,ids); seen=torch.zeros_like(mask); seen.scatter_(1,ids,True)
    unique=(seen&mask).sum(-1).float(); totals=mask.sum(-1)
    return {'coverage':(unique/totals).mean().item(), 'unique':unique.mean().item(), 'valid':correct.float().mean().item(), 'solved':(unique>0).float().mean().item()}

@torch.inference_mode()
def proposals(model,x,scale,attempts,seed,threshold=False):
    ng=torch.Generator().manual_seed(seed); ug=torch.Generator().manual_seed(seed+1)
    h=model.encode(x); blocks=[]
    for j in range(0,attempts,CHUNK):
        k=min(CHUNK,attempts-j); logits=model.decode(h,k,scale,ng)
        bits=logits>=0 if threshold else torch.rand(logits.shape,generator=ug)<logits.sigmoid()
        blocks.append((bits*POW).sum(-1))
    return torch.cat(blocks,1)

@torch.inference_mode()
def tune(model,data,seed):
    x,m=data; scores=[]
    for scale in ((0.,) if model.kind=='plain' else SCALES):
        score=np.mean([measure(proposals(model,x,scale,ATTEMPTS,seed+100*i),m)['coverage'] for i in range(3)])
        scores.append((float(score),scale))
    return max(scores,key=lambda a:a[0])[1]

@torch.inference_mode()
def timing(model,data,scale,seed,repeats=9):
    # Full batched pipeline incl RNG, decoding, dedup and oracle lookup.
    x,m=data; ts=[]
    for i in range(repeats+2):
        t=time.process_time_ns(); measure(proposals(model,x,scale,ATTEMPTS,seed+i),m)
        dt=(time.process_time_ns()-t)/1e9
        if i>=2: ts.append(dt)
    return statistics.median(ts)

@torch.inference_mode()
def deadline(model,data,scale,seed,budget):
    # Common actual CPU-time budget; only complete candidate blocks count.
    x,m=data; ng=torch.Generator().manual_seed(seed); ug=torch.Generator().manual_seed(seed+1)
    t=time.process_time_ns(); h=model.encode(x); seen=torch.zeros_like(m); valid=0; count=0
    while True:
        logits=model.decode(h,CHUNK,scale,ng)
        ids=((torch.rand(logits.shape,generator=ug)<logits.sigmoid())*POW).sum(-1)
        good=m.gather(1,ids); block=torch.zeros_like(m); block.scatter_(1,ids,True)
        newseen=seen|block; newvalid=valid+int(good.sum())
        if (time.process_time_ns()-t)/1e9>budget: break
        seen=newseen; valid=newvalid; count+=CHUNK
    u=(seen&m).sum(-1).float(); return {'coverage':(u/m.sum(-1)).mean().item(),'unique':u.mean().item(),'valid':valid/max(1,count*len(x)),'attempts':count}

@torch.inference_mode()
def tensor_memory(model,data,scale,seed):
    # PyTorch tracked tensor bytes: excludes allocator cache, Python, native workspaces.
    from torch.profiler import profile, ProfilerActivity
    x,m=data
    with profile(activities=[ProfilerActivity.CPU],profile_memory=True,record_shapes=True,with_stack=True) as p:
        measure(proposals(model,x,scale,ATTEMPTS,seed),m)
    with tempfile.TemporaryDirectory() as td:
        path=td+'/mem.raw.json.gz'; p.export_memory_timeline(path,device='cpu')
        with gzip.open(path,'rt') as f: events=json.load(f)
    pre=sum(e[2] for e in events if e[1]==1); live=pre; peak=live
    for _,action,nbytes,_ in events:
        if action!=1: live+=nbytes; peak=max(peak,live)
    return {'preexisting_bytes':pre,'peak_bytes':peak,'peak_extra_bytes':peak-pre}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--out',default='results.json'); parser.add_argument('--seeds',type=int,default=10); parser.add_argument('--steps',type=int,default=200); args=parser.parse_args()
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    trainset,val,test=dataset(); x,m=test; results=[]; kinds=['plain','noise','phase','latent']; mem={}
    for seed in range(args.seeds):
        models={}; records={}; order=kinds[seed%len(kinds):]+kinds[:seed%len(kinds)]
        for kind in order:
            model,train_time=train(kind,seed,trainset,args.steps); models[kind]=model
            scale=tune(model,val,seed+30000)
            r=measure(proposals(model,x,scale,ATTEMPTS,seed+40000),m)
            r.update(kind=kind,seed=seed,scale=scale,train_cpu_s=train_time,params=sum(p.numel() for p in model.parameters()))
            r['threshold_coverage']=measure(proposals(model,x,scale,ATTEMPTS,seed+40000,True),m)['coverage']
            r['zero_scale_coverage']=measure(proposals(model,x,0.,ATTEMPTS,seed+40000),m)['coverage']
            r['inference_cpu_s']=timing(model,test,scale,seed+50000); records[kind]=r
        budget=4*records['noise']['inference_cpu_s']
        for kind in order:
            r=records[kind]; r['budget_s']=budget
            deadline_runs=[deadline(models[kind],test,r['scale'],seed+60000+100*i,budget) for i in range(3)]
            r.update({'budget_'+k:float(np.mean([d[k] for d in deadline_runs])) for k in deadline_runs[0]}); results.append(r)
        if seed==0:
            for kind in kinds:
                try: mem[kind]=tensor_memory(models[kind],test,records[kind]['scale'],seed+40000)
                except Exception as exc: mem[kind]={'error':str(exc)}
        g=torch.Generator().manual_seed(seed+40001)
        results.append(dict(kind='uniform',seed=seed,**measure(torch.randint(256,(len(x),ATTEMPTS),generator=g),m)))
        print('seed',seed, ' '.join(f"{k}: {records[k]['coverage']:.3f} ({records[k]['scale']})" for k in kinds),flush=True)
        payload={'config':vars(args),'torch':torch.__version__,'python':platform.python_version(),'cpu':platform.processor(),'test_solution_counts':{'min':int(m.sum(-1).min()),'mean':m.sum(-1).float().mean().item(),'max':int(m.sum(-1).max())},'memory':mem,'rows':results}
        Path(args.out).write_text(json.dumps(payload,indent=2))
    keys=sorted(set().union(*(r.keys() for r in results)))
    with open(Path(args.out).with_suffix('.csv'),'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys); writer.writeheader(); writer.writerows(results)
    for kind in kinds+['uniform']:
        rr=[r for r in results if r['kind']==kind]
        print(kind, {k:round(statistics.mean(r[k] for r in rr),5) for k in ['coverage','unique','valid','solved','threshold_coverage','zero_scale_coverage','train_cpu_s','inference_cpu_s','budget_coverage','budget_attempts'] if k in rr[0]},flush=True)
    print('memory',mem,flush=True)

if __name__=='__main__': main()
