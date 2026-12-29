"""Experiment 014: compact dense-space optimizers, paired CPU budgets."""
import experiment13 as prev
from experiment13 import e,v,old,torch,nn,F,np,math,time,csv,argparse,random,itertools
from pathlib import Path
# Frozen before screening. Labels identify optimizer and learning rate.
SCREEN=['adam3','adam6','adam12','adamw6','adamw12','sgd30','sgd100','rms3','rms6','adafactor10','adafactor30','left6','left12','tangent6','tangent12','factrms6','factrms12','scn6']
LR={k: float(''.join(filter(str.isdigit,k)))/1000 for k in SCREEN}
# Output mode matrix W has shape (8, 12*(11+1)), bias included.
# A scale-normalized approximation to the factorization tangent metric is
# P(G) = G + alpha (W W^T G + G W^T W)/mean squared mode norm.
# Compute the right term as (G W^T) W, never materialize a 144x144 matrix.
@torch.no_grad()
def precondition(m,kind):
    w,b=m.out.weight,m.out.bias
    W=torch.cat((w.reshape(8,12,-1),b.reshape(8,12,1)),dim=-1).reshape(8,-1)
    G=torch.cat((w.grad.reshape(8,12,-1),b.grad.reshape(8,12,1)),dim=-1).reshape(8,-1)
    C=W@W.T; scale=C.diagonal().mean().clamp_min(1e-8)
    P=(C@G)/scale
    if kind.startswith('tangent'):P=(P+(G@W.T)@W/scale)*.5
    # retain identity path and keep update magnitude comparable
    P=(G+P)*.5;P=P*(G.norm()/(P.norm()+1e-12))
    p=P.reshape(8,12,-1);w.grad.copy_(p[:,:,:-1].reshape_as(w));b.grad.copy_(p[:,:,-1].flatten())
class FactorRMS:
    """Factored second moment for output weight, momentum-free; Adam for other params.
    This is an Adafactor-like control, not a claim of novel optimizer."""
    def __init__(self,m,lr):
        self.m=m;self.lr=lr;self.base=torch.optim.Adam(list(m.enc.parameters())+[m.out.bias],lr=lr,foreach=True)
        w=m.out.weight;self.r=torch.zeros(w.shape[0]);self.c=torch.zeros(w.shape[1]);self.t=0
    def zero_grad(self,set_to_none=True):self.m.zero_grad(set_to_none=set_to_none)
    @torch.no_grad()
    def step(self):
        self.base.step();self.t+=1;g=self.m.out.weight.grad;g2=g.square();self.r.mul_(.99).add_(g2.mean(1),alpha=.01);self.c.mul_(.99).add_(g2.mean(0),alpha=.01)
        est=self.r[:,None]*self.c[None,:]/self.r.mean().clamp_min(1e-20);u=g/(est/(1-.99**self.t)).clamp_min(1e-12).sqrt();u=u/u.square().mean().sqrt().clamp_min(1.)
        self.m.out.weight.add_(u,alpha=-self.lr)
    @property
    def state(self):return dict(self.base.state,**{})
def make(label,seed):
    if label=='scn6':return prev.make('shallow_fast',seed)
    if label.startswith('full'):return prev.make('dense_fast',seed)
    if label.startswith('deep_'):return prev.make('compact_dense_fast',seed)
    return prev.make('shallow_dense_fast',seed)
def optimizer(m,label):
    label=label.removeprefix("full_").removeprefix("deep_")
    lr=LR.get(label,.006)
    if label.startswith('adamw'):return torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01,foreach=True)
    if label.startswith('sgd'):return torch.optim.SGD(m.parameters(),lr=lr,momentum=.9,nesterov=True,foreach=True)
    if label.startswith('rms'):return torch.optim.RMSprop(m.parameters(),lr=lr,alpha=.99,momentum=.0,foreach=True)
    if label.startswith('adafactor'):return torch.optim.Adafactor(m.parameters(),lr=lr,foreach=False)
    if label.startswith('factrms'):return FactorRMS(m,lr)
    return torch.optim.Adam(m.parameters(),lr=lr,foreach=True)
def state_bytes(opt):
    n=sum(z.numel()*z.element_size() for d in opt.state.values() for z in d.values() if isinstance(z,torch.Tensor))
    if isinstance(opt,FactorRMS):n+=opt.r.numel()*opt.r.element_size()+opt.c.numel()*opt.c.element_size()
    return n
def train(m,x,y,seed,label,ms,steps=None):
    opt=optimizer(m,label);g=torch.Generator().manual_seed(90000+seed);t=time.process_time_ns();i=0
    while (i<steps if steps is not None else (not i or (time.process_time_ns()-t)/1e6<ms)):
        ix=torch.randint(len(x),(old.BATCH,),generator=g);opt.zero_grad(set_to_none=True);loss=old.nll(m(x[ix]),y[ix]);loss.backward()
        if label.startswith(('left','tangent')):precondition(m,label)
        opt.step();i+=1
    elapsed=(time.process_time_ns()-t)/1e6
    return i,elapsed,state_bytes(opt),float(loss.detach())
def evaluate(m,x,y):
    ex=v.Expanded(m) if isinstance(m,v.Learned) else m
    with torch.inference_mode():
        eq=float((m(x)-ex(x)).abs().max());assert eq<1e-4
        nll=float(old.nll(ex(x),y))
    for _ in range(2):prev.decode(ex,x,y,'stream',attempts=32)
    r=dict(deploy_bytes=sum(z.numel()*z.element_size() for z in itertools.chain(ex.parameters(),ex.buffers())),nll=nll,expansion_error=eq)
    for name,kw in [('fixed32',dict(attempts=32)),('fixed256',dict(attempts=256)),('b4',dict(budget=4)),('b8',dict(budget=8))]:
        reps=[prev.decode(ex,x,y,'stream',**kw) for _ in range(3)]
        for key in reps[0]:r[name+'_'+key]=float(np.mean([z[key] for z in reps]))
    return r,ex
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--task',required=True,choices=e.TASKS);ap.add_argument('--seeds',required=True);ap.add_argument('--models',default=','.join(SCREEN));ap.add_argument('--out',required=True);ap.add_argument('--steps',type=int);ap.add_argument('--profile',action='store_true');a=ap.parse_args()
    seeds=list(map(int,a.seeds.split(',')));rows=[]
    # Warm up optimizer machinery outside budgets equally before any measured run.
    for label in a.models.split(','):
        m=make(label,0);xx=torch.randn(64,12);yy=torch.randint(2,(64,8,12)).float();train(m,xx,yy,0,label,0,steps=2)
    for seed in seeds:
        x,y,xt,yt=e.route_data(seed) if a.task=='routes' else v.data(seed,a.task)
        kinds=a.models.split(',');random.Random(14000+seed).shuffle(kinds)
        for label in kinds:
            m=make(label,seed);p=sum(z.numel() for z in m.parameters());budget=800 if label.startswith('full') else 400
            steps,ms,mem,loss=train(m,x,y,seed,label,budget,a.steps);m.eval()
            r=dict(task=a.task,seed=seed,model=label,params=p,train_budget=budget,train_steps=steps,train_ms=ms,optimizer_state_bytes=mem,final_train_loss=loss)
            metrics,ex=evaluate(m,xt,yt);r.update(metrics);r['peak_inference_tensor_bytes']=prev.memory(ex,xt,yt,'stream') if a.profile and seed==seeds[0] else None
            rows.append(r);print(a.task,seed,label,p,steps,round(r['b4_cov'],2),round(r['fixed256_cov'],2),flush=True)
        # atomic on local filesystem, no incremental mounted-file race
        tmp=Path(a.out+'.tmp');f=tmp.open('w',newline='');w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);f.close();tmp.replace(a.out)
if __name__=='__main__':main()
