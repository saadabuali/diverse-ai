"""Round 2: entropy regularization. Reuse V0.1 architecture and evaluation.
Lambda=.25 (sum of bit entropies in nats), fixed before running.
"""
import argparse, csv, json, math, statistics, time, platform
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import floating_phase_experiment as e
KINDS=['plain','noise','phase','latent']; LAMS=[0.,.25]
def entropy(l):
    return (F.softplus(l)-l*l.sigmoid()).sum(-1).mean()
def train(kind,seed,data,steps,lam,budget=None):
    torch.manual_seed(seed); model=e.Solver(kind); opt=torch.optim.Adam(model.parameters(),lr=.003)
    x,mask=data; batchg=torch.Generator().manual_seed(seed+10000); noiseg=torch.Generator().manual_seed(seed+20000)
    start=time.process_time(); n=0
    while (n<steps if budget is None else time.process_time()-start<budget):
        ix=torch.randint(len(x),(e.B,),generator=batchg); target=mask[ix].float()
        logits=model.decode(model.encode(x[ix]),e.K,1.,noiseg)
        logp=logits@e.BITS.T-F.softplus(logits).sum(-1,keepdim=True)
        mix=torch.logsumexp(logp,dim=1)-math.log(e.K)
        loss=-(mix*target).sum(-1).div(target.sum(-1)).mean()
        if lam: loss=loss+lam*entropy(logits)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); n+=1
    return model.eval(),time.process_time()-start,n
@torch.inference_mode()
def diagnostic(model,x,scale,seed):
    l=model.decode(model.encode(x),32,scale,torch.Generator().manual_seed(seed))
    p=l.sigmoid().mean(1).clamp(1e-7,1-1e-7)
    marginal=(-(p*p.log()+(1-p)*(1-p).log())).sum(-1).mean().item(); cond=entropy(l).item()
    return {'conditional_entropy':cond,'entropy_gap':marginal-cond}
def evaluate(model,kind,seed,lam,t,n,regime,val,test):
    x,m=test; scale=e.tune(model,val,seed+30000)
    r=e.measure(e.proposals(model,x,scale,e.ATTEMPTS,seed+40000),m)
    r.update(kind=kind,seed=seed,lam=lam,regime=regime,scale=scale,train_cpu_s=t,steps=n,params=sum(p.numel() for p in model.parameters()))
    r['threshold_coverage']=e.measure(e.proposals(model,x,scale,e.ATTEMPTS,seed+40000,True),m)['coverage']
    r['zero_scale_coverage']=e.measure(e.proposals(model,x,0.,e.ATTEMPTS,seed+40000),m)['coverage']
    r['inference_cpu_s']=e.timing(model,test,scale,seed+50000)
    r.update(diagnostic(model,x,scale,seed+70000))
    r.update({'active_'+k:v for k,v in diagnostic(model,x,1.,seed+70000).items()})
    return r
def main():
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,default=10); p.add_argument('--steps',type=int,default=200); p.add_argument('--out',default='fpn_v02_results.json'); args=p.parse_args()
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    trainset,val,test=e.dataset(); x,m=test; rows=[]; mem={}; out=Path(args.out)
    for seed in range(args.seeds):
        order=KINDS[seed%4:]+KINDS[:seed%4]; variants=LAMS if seed%2==0 else LAMS[::-1]
        budget=None; train_budget=None
        for regime in ['fixed_steps','matched_train_cpu']:
            models={}; records={}
            for kind in order:
                for lam in variants:
                    model,t,n=train(kind,seed,trainset,args.steps,lam,budget=train_budget if regime=='matched_train_cpu' else None)
                    key=(kind,lam); models[key]=model; records[key]=evaluate(model,kind,seed,lam,t,n,regime,val,test)
            if regime=='fixed_steps':
                budget=4*records['noise',0.]['inference_cpu_s']; train_budget=records['noise',0.]['train_cpu_s']
            samples={key:[] for key in records}; keys=list(records)
            for i in range(3):
                for key in (keys if i%2==0 else keys[::-1]):
                    samples[key].append(e.deadline(models[key],test,records[key]['scale'],seed+60000+100*i,budget))
            for key,r in records.items():
                r['budget_s']=budget; r['train_budget_s']=train_budget
                r.update({'budget_'+k:float(np.mean([d[k] for d in samples[key]])) for k in samples[key][0]}); rows.append(r)
            if regime=='fixed_steps' and seed==0:
                for kind in ['noise','phase']:
                    for lam in LAMS:
                        for scale in [records[kind,lam]['scale'],.5]:
                            key=f'{kind}/{lam}/{scale}'
                            if key not in mem: mem[key]=e.tensor_memory(models[kind,lam],test,scale,seed+40000)
            print('seed',seed,regime,' '.join(f'{k}/{l}: {records[k,l]["coverage"]:.4f} budget={records[k,l]["budget_coverage"]:.4f} steps={records[k,l]["steps"]}' for k in KINDS for l in LAMS),flush=True)
        g=torch.Generator().manual_seed(seed+40001)
        rows.append(dict(kind='uniform',seed=seed,regime='fixed_steps',lam=None,**e.measure(torch.randint(256,(len(x),e.ATTEMPTS),generator=g),m)))
        out.write_text(json.dumps({'config':vars(args),'lambda':.25,'torch':torch.__version__,'python':platform.python_version(),'cpu':platform.processor(),'memory':mem,'rows':rows},indent=2))
    keys=sorted(set().union(*(r.keys() for r in rows)))
    with out.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys); writer.writeheader(); writer.writerows(rows)
    for regime in ['fixed_steps','matched_train_cpu']:
        for kind in KINDS:
            for lam in LAMS:
                rr=[r for r in rows if r['regime']==regime and r['kind']==kind and r['lam']==lam]
                print(regime,kind,lam,{k:round(statistics.mean(r[k] for r in rr),6) for k in ['coverage','unique','valid','threshold_coverage','zero_scale_coverage','conditional_entropy','active_entropy_gap','train_cpu_s','steps','inference_cpu_s','budget_coverage','budget_attempts']},flush=True)
    print('memory',mem,flush=True)
if __name__=='__main__': main()
