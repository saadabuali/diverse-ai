"""Experiment 008. CPU-only, identical parameter count, cached mixture decoders."""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import argparse,csv,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1); torch.set_num_interop_threads(1)
D=12; K=8; H=30; R=3; NTRAIN=1536; NTEST=256; BATCH=64; BLOCK=32
METHODS=['scn','latent','direct']; BITS=2**torch.arange(D,dtype=torch.int32)
def data(seed,task):
    g=torch.Generator().manual_seed(8000+seed+1000*(task=='entangled'))
    w=torch.randn(D,24,generator=g)/math.sqrt(D); b=torch.randn(24,generator=g)*.25
    if task=='factorial':
        v=torch.randn(24,D,generator=g)/math.sqrt(24); c=torch.randn(D,generator=g)*.15
    else:
        v=torch.randn(K,24,D,generator=g)/math.sqrt(24); c=torch.randn(K,D,generator=g)*.15
    xs=[]; ys=[]; count=0
    while count<NTRAIN+NTEST:
        x=torch.randn(2048,D,generator=g); h=torch.tanh(x@w+b)
        if task=='factorial':
            base=h@v+c>0; flips=((torch.arange(K)[:,None]>>torch.arange(3))&1).bool().repeat_interleave(4,dim=1)
            y=base[:,None,:]^flips[None,:,:]
        else: y=torch.einsum('nh,khd->nkd',h,v)+c>0
        ids=(y*BITS).sum(-1).sort(-1).values; good=(ids[:,1:]!=ids[:,:-1]).all(-1)
        xs.append(x[good]); ys.append(y[good].float()); count+=int(good.sum())
    x=torch.cat(xs)[:NTRAIN+NTEST]; y=torch.cat(ys)[:NTRAIN+NTEST]
    order=torch.rand(len(x),K,generator=g).argsort(-1)
    y=y.gather(1,order[:,:,None].expand(-1,-1,D))
    return x[:NTRAIN],y[:NTRAIN],x[NTRAIN:],y[NTRAIN:]
class Model(nn.Module):
    def __init__(self,kind):
        super().__init__(); self.kind=kind
        self.enc=nn.Sequential(nn.Linear(D,H),nn.Tanh(),nn.Linear(H,H),nn.Tanh())
        if kind=='scn':
            self.basis=nn.Linear(H,(R+1)*D); self.codes=nn.Parameter(torch.randn(K,R)*.5)
        elif kind=='latent':
            self.proj=nn.Linear(H,H,bias=False); self.codes=nn.Parameter(torch.randn(K,H)*.5); self.out=nn.Linear(H,D)
        elif kind=='direct':
            self.proj=nn.Linear(H,12,bias=False); self.out=nn.Linear(12,K*D,bias=False)
        else: raise ValueError(kind)
    def forward(self,x):
        h=self.enc(x)
        if self.kind=='scn':
            basis=self.basis(h).reshape(-1,R+1,D); return basis[:,:1,:]+self.codes@basis[:,1:,:]
        if self.kind=='latent': return self.out(torch.tanh(self.proj(h)[:,None,:]+self.codes))
        return self.out(torch.tanh(self.proj(h))).reshape(-1,K,D)
    def scn_expanded(self,x):
        h=self.enc(x); w=self.basis.weight.reshape(R+1,D,H); b=self.basis.bias.reshape(R+1,D)
        weights=w[:1]+torch.einsum('kr,rdh->kdh',self.codes,w[1:]); biases=b[:1]+self.codes@b[1:]
        return F.linear(h,weights.reshape(K*D,H),biases.reshape(K*D)).reshape(-1,K,D)
def nll(logits,y):
    logp=y@logits.transpose(-1,-2)-F.softplus(logits).sum(-1)[:,None,:]
    return -(torch.logsumexp(logp,dim=-1)-math.log(K)).mean()
def train(model,x,y,seed,train_ms,steps):
    opt=torch.optim.Adam(model.parameters(),lr=.003); g=torch.Generator().manual_seed(90000+seed)
    t=time.process_time_ns(); step=0
    while True:
        if steps is not None:
            if step>=steps: break
        elif step and (time.process_time_ns()-t)/1e6>=train_ms: break
        ix=torch.randint(len(x),(BATCH,),generator=g)
        opt.zero_grad(set_to_none=True); loss=nll(model(x[ix]),y[ix]); loss.backward(); opt.step(); step+=1
    return step,(time.process_time_ns()-t)/1e6,float(loss.detach())
@torch.inference_mode()
def evaluate(model,x,y,seed,attempts=None,budget_ms=None,expanded=False):
    g=torch.Generator().manual_seed(seed); t=time.process_time_ns()
    logits=model.scn_expanded(x) if expanded else model(x); probs=logits.sigmoid()
    target=(y*BITS).sum(-1); seen=torch.zeros(len(x),K,dtype=torch.bool); ix=torch.arange(len(x))[:,None]
    correct=count=attempted=0
    while True:
        if attempts is not None and count>=attempts: break
        if budget_ms is not None and (time.process_time_ns()-t)/1e6>=budget_ms: break
        block=BLOCK if attempts is None else min(BLOCK,attempts-count)
        modes=torch.randint(K,(len(x),block),generator=g); draws=torch.rand(len(x),block,D,generator=g)<probs[ix,modes]
        ids=(draws*BITS).sum(-1); hits=ids[:,:,None]==target[:,None,:]
        add=hits.any(1); newcorrect=int(hits.any(-1).sum()); attempted+=block; newseen=seen|add
        if budget_ms is not None and (time.process_time_ns()-t)/1e6>budget_ms: break
        seen=newseen; correct+=newcorrect; count+=block
    elapsed=(time.process_time_ns()-t)/1e6
    return dict(coverage=float(seen.float().mean())*100,unique=float(seen.sum(1).float().mean()),accuracy=correct/(len(x)*count) if count else 0.,attempts=count,attempted=attempted,cpu_ms=elapsed)
@torch.inference_mode()
def deterministic(model,x,y):
    p=model(x); ids=((p>0)*BITS).sum(-1); tgt=(y*BITS).sum(-1); hit=ids[:,:,None]==tgt[:,None,:]
    return float(hit.any(1).float().mean())*100,float(hit.any(-1).float().mean())
@torch.inference_mode()
def memory(model,x,y,seed):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as p:
        evaluate(model,x,y,seed,attempts=32)
    live=peak=0
    for e in sorted(p.events(),key=lambda e:e.time_range.start):
        live+=e.self_cpu_memory_usage; peak=max(peak,live)
    return peak
@torch.inference_mode()
def cache_time(model,x,expanded=False):
    ts=[]
    for i in range(40):
        t=time.process_time_ns(); z=(model.scn_expanded(x) if expanded else model(x)).sigmoid(); ts.append((time.process_time_ns()-t)/1e6)
    return float(np.median(ts[5:]))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default='.'); ap.add_argument('--seeds',type=int,default=10); ap.add_argument('--start',type=int,default=0); ap.add_argument('--train-ms',type=float,default=800); ap.add_argument('--steps',type=int,default=300); ap.add_argument('--task',choices=['both','factorial','entangled'],default='both'); a=ap.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); rows=[]; path=out/'scn_v08_results.csv'
    with open(path,'a' if a.start or a.task=='entangled' else 'w',newline='') as f:
        writer=None; needheader=f.tell()==0
        for task in ('factorial','entangled') if a.task=='both' else (a.task,):
            for seed in range(a.start,a.start+a.seeds):
                x,y,xt,yt=data(seed,task)
                for regime in ('time','steps'):
                    order=np.random.default_rng(101+seed+100*(task=='entangled')).permutation(METHODS)
                    for kind in order:
                        torch.manual_seed(1000+seed); m=Model(kind); params=sum(p.numel() for p in m.parameters()); assert params==2832,params
                        steps,trainms,loss=train(m,x,y,seed,a.train_ms,None if regime=='time' else a.steps); m.eval()
                        with torch.inference_mode():
                            testnll=float(nll(m(xt),yt)); detcov,detacc=deterministic(m,xt,yt); eq=float((m(xt)-m.scn_expanded(xt)).abs().max()) if kind=='scn' else None
                        for _ in range(3): evaluate(m,xt,yt,123,attempts=32)
                        fixed=[evaluate(m,xt,yt,60000+seed,attempts=32) for _ in range(7)]
                        row=dict(task=task,seed=seed,regime=regime,model=kind,params=params,train_steps=steps,train_ms=trainms,train_loss=loss,test_nll=testnll,det_coverage=detcov,det_accuracy=detacc,eq_logit_max=eq,cache_ms=cache_time(m,xt),peak_tensor_bytes=memory(m,xt,yt,seed) if regime=='time' else None)
                        for key in fixed[0]: row['fixed_'+key]=float(np.median([z[key] for z in fixed]))
                        for budget in (2,8):
                            rr=[evaluate(m,xt,yt,70000+seed*100+j,budget_ms=budget) for j in range(9)]
                            for key in rr[0]: row[f'budget{budget}_{key}']=float(np.mean([z[key] for z in rr]))
                        if kind=='scn':
                            rr=[evaluate(m,xt,yt,60000+seed,attempts=32,expanded=True) for _ in range(7)]
                            row['expanded_ms']=float(np.median([z['cpu_ms'] for z in rr])); row['expanded_coverage']=rr[0]['coverage']; row['expanded_accuracy']=rr[0]['accuracy']; row['expanded_cache_ms']=cache_time(m,xt,True)
                        else: row.update(expanded_ms=None,expanded_coverage=None,expanded_accuracy=None,expanded_cache_ms=None)
                        if writer is None:
                            writer=csv.DictWriter(f,fieldnames=list(row));
                            if needheader: writer.writeheader()
                        writer.writerow(row); f.flush(); rows.append(row)
                        print(f'{task:10} {seed:02d} {regime:5} {kind:6} steps={steps:4d} train={trainms:.1f}ms fixed={row["fixed_coverage"]:.2f}% budget8={row["budget8_coverage"]:.2f}% det={detcov:.2f}%',flush=True)
    print('completed',len(rows),'training runs',flush=True)
if __name__=='__main__': main()
