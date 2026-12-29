"""Experiment 009: nested rank 3/7, genuine sparse inference; CPU only."""
import scn_v08_experiment as old
from scn_v08_experiment import torch,nn,F,np,math,time,csv,argparse,Path
K,D=old.K,old.D
PENALTY=.05
class Elastic(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(D,32),nn.Tanh(),nn.Linear(32,18),nn.Tanh())
        self.basis=nn.Linear(18,8*D,bias=False)
        self.codes=nn.Parameter(torch.randn(K,7)*.5)
        self.gate=nn.Linear(18,2)
        with torch.no_grad(): self.gate.weight.zero_(); self.gate.bias.zero_()
        self.route='adaptive'
    def low(self,h):
        b=F.linear(h,self.basis.weight[:4*D]).reshape(-1,4,D)
        return b[:,:1]+self.codes[:,:3]@b[:,1:]
    def extra(self,h):
        b=F.linear(h,self.basis.weight[4*D:]).reshape(-1,4,D)
        return self.codes[:,3:]@b
    def train_loss(self,x,y):
        h=self.enc(x); low=self.low(h); high=low+self.extra(h); p=self.gate(h).softmax(-1)
        def per(z):
            logp=y@z.transpose(-1,-2)-F.softplus(z).sum(-1)[:,None,:]
            return -(torch.logsumexp(logp,dim=-1)-math.log(K)).mean(-1)
        return (p[:,0]*per(low)+p[:,1]*(per(high)+PENALTY)).mean()
    def forward(self,x):
        h=self.enc(x); low=self.low(h)
        if self.route=='low': return low
        if self.route=='high': return low+self.extra(h)
        mask=self.gate(h).argmax(-1)==1
        if self.route=='dense': return low+mask[:,None,None]*self.extra(h)
        idx=mask.nonzero().flatten()
        if idx.numel(): low[idx]+=self.extra(h[idx])
        return low
    def high_fraction(self,x):
        return float((self.gate(self.enc(x)).argmax(-1)==1).float().mean())

def train(m,x,y,seed,train_ms,steps):
    opt=torch.optim.Adam(m.parameters(),lr=.003); g=torch.Generator().manual_seed(90000+seed)
    t=time.process_time_ns(); step=0
    while (step<steps if steps is not None else not step or (time.process_time_ns()-t)/1e6<train_ms):
        ix=torch.randint(len(x),(old.BATCH,),generator=g); opt.zero_grad(set_to_none=True)
        loss=m.train_loss(x[ix],y[ix]) if isinstance(m,Elastic) else old.nll(m(x[ix]),y[ix])
        loss.backward(); opt.step(); step+=1
    return step,(time.process_time_ns()-t)/1e6,float(loss.detach())

def evaluate_row(m,xt,yt,seed,profile):
    for _ in range(3): old.evaluate(m,xt,yt,123,attempts=32)
    fixed=[old.evaluate(m,xt,yt,60000+seed,attempts=32) for _ in range(7)]
    row={'cache_ms':old.cache_time(m,xt),'peak_tensor_bytes':old.memory(m,xt,yt,seed) if profile else None}
    with torch.inference_mode():
        row['test_nll']=float(old.nll(m(xt),yt)); row['det_coverage'],row['det_accuracy']=old.deterministic(m,xt,yt)
    for key in fixed[0]: row['fixed_'+key]=float(np.median([z[key] for z in fixed]))
    for budget in (2,8):
        rr=[old.evaluate(m,xt,yt,70000+seed*100+j,budget_ms=budget) for j in range(9)]
        for key in rr[0]: row[f'budget{budget}_{key}']=float(np.mean([z[key] for z in rr]))
    return row

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default='.'); ap.add_argument('--seeds',type=int,default=10); ap.add_argument('--train-ms',type=float,default=800); ap.add_argument('--steps',type=int,default=300); ap.add_argument('--task',choices=['factorial','entangled','both'],default='both'); a=ap.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    with open(out/'scn_v09_results.csv','w',newline='') as f:
        writer=None
        for task in ('factorial','entangled') if a.task=='both' else (a.task,):
            for seed in range(a.seeds):
                x,y,xt,yt=old.data(seed,task)
                for regime in ('time','steps'):
                    for kind in np.random.default_rng(101+seed+100*(task=='entangled')).permutation(['scn','latent','direct','elastic']):
                        torch.manual_seed(1000+seed); m=Elastic() if kind=='elastic' else old.Model(kind)
                        params=sum(p.numel() for p in m.parameters()); assert params==2832,params
                        steps,ms,loss=train(m,x,y,seed,a.train_ms,None if regime=='time' else a.steps); m.eval()
                        high=err=None
                        if kind=='elastic':
                            with torch.inference_mode():
                                high=m.high_fraction(xt); m.route='adaptive'; aa=m(xt); m.route='dense'; dd=m(xt); err=float((aa-dd).abs().max()); assert torch.allclose(aa,dd,atol=2e-5,rtol=2e-5)
                        routes=['adaptive','low','high','dense'] if kind=='elastic' else ['original']
                        routes=np.random.default_rng(2000+seed).permutation(routes)
                        for route in routes:
                            if kind=='elastic': m.route=route
                            row=dict(task=task,seed=seed,regime=regime,model=kind if route in ('adaptive','original') else 'elastic_'+route,params=params,train_steps=steps,train_ms=ms,train_loss=loss,high_fraction=(high if route in ('adaptive','dense') else float(route=='high')) if kind=='elastic' else None,equivalence_error=err)
                            row.update(evaluate_row(m,xt,yt,seed,regime=='time'))
                            if writer is None: writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader()
                            writer.writerow(row); f.flush()
                            print(task,seed,regime,row['model'],steps,round(ms,1),'rank7',row['high_fraction'],'fixed',round(row['fixed_coverage'],2),'budget8',round(row['budget8_coverage'],2),flush=True)
if __name__=='__main__': main()
