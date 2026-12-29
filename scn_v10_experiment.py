"""Progressive rank objective. Same benchmark/parameter cap; CPU-only."""
import scn_v08_experiment as old
from scn_v09_experiment import Elastic
from scn_v08_experiment import torch,nn,F,np,math,time,csv,argparse,Path
K,D=old.K,old.D
RANKS=(1,3,7)
class Basis(nn.Module):
    def __init__(self,rank,progressive=False):
        super().__init__(); self.rank=rank; self.route=rank; self.progressive=progressive
        a,b,b1,b3={1:(42,34,True,False),7:(27,19,False,True)}[rank]
        self.enc=nn.Sequential(nn.Linear(D,a,bias=b1),nn.Tanh(),nn.Linear(a,b),nn.Tanh())
        self.basis=nn.Linear(b,(rank+1)*D,bias=b3)
        self.codes=nn.Parameter(torch.randn(K,rank)*.5)
    def from_h(self,h,r):
        # Slice BEFORE projection: no inactive component calculation.
        b=F.linear(h,self.basis.weight[:(r+1)*D],None if self.basis.bias is None else self.basis.bias[:(r+1)*D]).reshape(-1,r+1,D)
        return b[:,:1]+self.codes[:,:r]@b[:,1:]
    def forward(self,x): return self.from_h(self.enc(x),self.route)
    def train_loss(self,x,y):
        h=self.enc(x)
        if not self.progressive: return old.nll(self.from_h(h,self.rank),y)
        b=self.basis(h).reshape(-1,8,D)
        # Compute all projections once, supervise every nested prefix equally.
        return sum(old.nll(b[:,:1]+self.codes[:,:r]@b[:,1:r+1],y) for r in RANKS)/3
class SCN(old.Model):
    def __init__(self): super().__init__('scn'); self.expanded=False
    def forward(self,x): return self.scn_expanded(x) if self.expanded else super().forward(x)
def train(m,x,y,seed,ms,steps):
    opt=torch.optim.Adam(m.parameters(),lr=.003); g=torch.Generator().manual_seed(90000+seed)
    t=time.process_time_ns(); step=0
    while (step<steps if steps is not None else not step or (time.process_time_ns()-t)/1e6<ms):
        ix=torch.randint(len(x),(old.BATCH,),generator=g); opt.zero_grad(set_to_none=True)
        loss=m.train_loss(x[ix],y[ix]) if isinstance(m,(Basis,Elastic)) else old.nll(m(x[ix]),y[ix]); loss.backward(); opt.step(); step+=1
    return step,(time.process_time_ns()-t)/1e6,float(loss.detach())
def evaluate(m,x,y,seed,profile):
    for _ in range(2): old.evaluate(m,x,y,123,attempts=32)
    fixed=[old.evaluate(m,x,y,60000+seed,attempts=32) for _ in range(5)]
    row={'cache_ms':old.cache_time(m,x),'peak_tensor_bytes':old.memory(m,x,y,seed) if profile else None}
    with torch.inference_mode():
        row['test_nll']=float(old.nll(m(x),y)); row['det_coverage'],row['det_accuracy']=old.deterministic(m,x,y)
    for k in fixed[0]: row['fixed_'+k]=float(np.median([v[k] for v in fixed]))
    for budget in (2,8):
        rr=[old.evaluate(m,x,y,70000+seed*100+j,budget_ms=budget) for j in range(7)]
        for k in rr[0]:row[f'budget{budget}_{k}']=float(np.mean([v[k] for v in rr]))
    return row
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default='.'); ap.add_argument('--task',required=True,choices=['factorial','entangled']); ap.add_argument('--seeds',type=int,default=10); ap.add_argument('--train-ms',type=float,default=800); ap.add_argument('--steps',type=int,default=300); a=ap.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    kinds=['fixed1','scn','fixed7','progressive','elastic','latent','direct']
    with open(out/f'{a.task}.csv','w',newline='') as f:
        writer=None
        for seed in range(a.seeds):
            x,y,xt,yt=old.data(seed,a.task)
            for regime in ('time','steps'):
                for kind in np.random.default_rng(101+seed+100*(a.task=='entangled')).permutation(kinds):
                    torch.manual_seed(1000+seed)
                    m=Basis(1) if kind=='fixed1' else Basis(7,kind=='progressive') if kind in ('fixed7','progressive') else SCN() if kind=='scn' else Elastic() if kind=='elastic' else old.Model(kind)
                    params=sum(p.numel() for p in m.parameters()); assert params==2832,(kind,params)
                    steps,ms,loss=train(m,x,y,seed,a.train_ms,None if regime=='time' else a.steps); m.eval()
                    routes=[1,3,7] if kind in ('fixed7','progressive') else ['factored','expanded'] if kind=='scn' else ['adaptive','low','high'] if kind=='elastic' else ['default']
                    for route in np.random.default_rng(2000+seed).permutation(routes):
                        if isinstance(m,Basis) and kind!='fixed1': m.route=int(route)
                        if kind=='scn': m.expanded=route=='expanded'
                        if kind=='elastic':m.route=route
                        name=kind+('_r'+str(route) if kind in ('fixed7','progressive') else '_'+route if kind in ('scn','elastic') else '')
                        row=dict(task=a.task,seed=seed,regime=regime,model=name,params=params,train_steps=steps,train_ms=ms,train_loss=loss)
                        row.update(evaluate(m,xt,yt,seed,regime=='time'))
                        if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                        writer.writerow(row);f.flush()
                        print(a.task,seed,regime,name,steps,round(ms,1),round(row['fixed_coverage'],2),round(row['budget8_coverage'],2),flush=True)
if __name__=='__main__': main()
