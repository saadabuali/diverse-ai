"""Experiment 011, CPU-only paired screening and validation."""
import scn_v08_experiment as old
from scn_v08_experiment import torch,nn,F,np,math,time,csv,argparse
import random
D,K=old.D,old.K
TASKS=['factorial','entangled','interaction']
SCREEN=['direct','scn3','learned7','dense_same','dense_matched','orth_fixed','orth_reg','compact7','compact_dense']
Q=torch.tensor([[(-1.)**((i&j).bit_count()) for j in range(8)] for i in range(8)])/math.sqrt(8)
def data(seed,task):
    if task!='interaction':return old.data(seed,task)
    g=torch.Generator().manual_seed(18000+seed)
    w=torch.randn(D,24,generator=g)/math.sqrt(D); b=torch.randn(24,generator=g)*.25
    v=torch.randn(K,24,D,generator=g)/math.sqrt(24); c=torch.randn(K,D,generator=g)*.15
    xs=[];ys=[];count=0
    while count<old.NTRAIN+old.NTEST:
        x=torch.randn(2048,D,generator=g); h=torch.tanh(x@w+b)
        f=torch.einsum('nh,khd->nkd',h,v)+c
        s=torch.sigmoid(2*x[:,0:1])[:,None,:];o=torch.ones_like(s)
        amp=torch.cat([o,o,o,s,o,s,s,s],dim=1)
        y=torch.einsum('kr,nrd->nkd',Q,f*amp)>0
        ids=(y*old.BITS).sum(-1).sort(-1).values;good=(ids[:,1:]!=ids[:,:-1]).all(-1)
        xs.append(x[good]);ys.append(y[good].float());count+=int(good.sum())
    x=torch.cat(xs)[:old.NTRAIN+old.NTEST];y=torch.cat(ys)[:len(x)]
    order=torch.rand(len(x),K,generator=g).argsort(-1);y=y.gather(1,order[:,:,None].expand(-1,-1,D))
    return x[:old.NTRAIN],y[:old.NTRAIN],x[old.NTRAIN:],y[old.NTRAIN:]
class Learned(nn.Module):
    def __init__(self,compact=False,reg=False):
        super().__init__();a,b=(16,9) if compact else (27,19)
        self.enc=nn.Sequential(nn.Linear(D,a,bias=False),nn.Tanh(),nn.Linear(a,b),nn.Tanh());self.basis=nn.Linear(b,K*D);self.codes=nn.Parameter(torch.randn(K,7)*.5);self.reg=reg
    def forward(self,x):
        b=self.basis(self.enc(x)).reshape(-1,K,D);return b[:,:1]+self.codes@b[:,1:]
    def effective(self):
        w=self.basis.weight.reshape(K,D,-1);b=self.basis.bias.reshape(K,D)
        return (w[:1]+torch.einsum('kr,rdh->kdh',self.codes,w[1:])).reshape(K*D,-1),(b[:1]+self.codes@b[1:]).flatten()
    def train_loss(self,x,y):
        loss=old.nll(self(x),y)
        if self.reg:
            z=F.normalize(self.codes-self.codes.mean(0),dim=0);loss=loss+.05*(z.T@z-torch.eye(7)).square().sum()/7
        return loss
class Dense(nn.Module):
    def __init__(self,a,b):
        super().__init__();self.enc=nn.Sequential(nn.Linear(D,a,bias=False),nn.Tanh(),nn.Linear(a,b),nn.Tanh());self.out=nn.Linear(b,K*D)
    def forward(self,x):return self.out(self.enc(x)).reshape(-1,K,D)
class Orth(Dense):
    def forward(self,x):return Q@self.out(self.enc(x)).reshape(-1,K,D)
class Expanded(nn.Module):
    def __init__(self,m):
        super().__init__();self.enc=m.enc
        with torch.no_grad():
            if isinstance(m,Learned):w,b=m.effective()
            elif isinstance(m,Orth):
                w=torch.einsum('kr,rdh->kdh',Q,m.out.weight.reshape(K,D,-1)).reshape(K*D,-1);b=(Q@m.out.bias.reshape(K,D)).flatten()
            else:
                w0=m.basis.weight.reshape(4,D,-1);b0=m.basis.bias.reshape(4,D);w=(w0[:1]+torch.einsum('kr,rdh->kdh',m.codes,w0[1:])).reshape(K*D,-1);b=(b0[:1]+m.codes@b0[1:]).flatten()
            self.register_buffer('weight',w.detach().clone());self.register_buffer('bias',b.detach().clone())
    def forward(self,x):return F.linear(self.enc(x),self.weight,self.bias).reshape(-1,K,D)
def make(kind,seed):
    torch.manual_seed(1000+seed)
    if kind in ('direct','latent'):return old.Model(kind)
    if kind=='scn3':return old.Model('scn')
    if kind in ('learned7','orth_reg','compact7'):return Learned(kind=='compact7',kind=='orth_reg')
    if kind=='dense_matched':return Dense(33,18)
    if kind=='compact_dense':return Dense(18,9)
    base=Learned();m=Orth(27,19) if kind=='orth_fixed' else Dense(27,19)
    with torch.no_grad():
        m.enc.load_state_dict(base.enc.state_dict());w,b=base.effective()
        if kind=='orth_fixed':w=torch.einsum('rk,kdh->rdh',Q.T,w.reshape(K,D,-1)).reshape(K*D,-1);b=(Q.T@b.reshape(K,D)).flatten()
        m.out.weight.copy_(w);m.out.bias.copy_(b)
        probe=torch.randn(32,D);assert (base(probe)-m(probe)).abs().max()<2e-6
    return m
def train(m,x,y,seed,ms):
    opt=torch.optim.Adam(m.parameters(),lr=.003);g=torch.Generator().manual_seed(90000+seed);t=time.process_time_ns();steps=0
    while not steps or (time.process_time_ns()-t)/1e6<ms:
        ix=torch.randint(len(x),(old.BATCH,),generator=g);opt.zero_grad(set_to_none=True)
        loss=m.train_loss(x[ix],y[ix]) if isinstance(m,Learned) else old.nll(m(x[ix]),y[ix]);loss.backward();opt.step();steps+=1
    return steps,(time.process_time_ns()-t)/1e6
def evaluate(m,x,y,seed,profile):
    e=Expanded(m) if isinstance(m,(Learned,Orth)) or getattr(m,'kind',None)=='scn' else m
    with torch.inference_mode():
        eq=float((m(x)-e(x)).abs().max());assert eq<1e-4
        nll=float(old.nll(e(x),y));det,detacc=old.deterministic(e,x,y)
    for _ in range(2):old.evaluate(e,x,y,123,attempts=32)
    fixed=[old.evaluate(e,x,y,60000+seed,attempts=32) for _ in range(3)]
    row=dict(logit_error=eq,nll=nll,det_coverage=det,det_accuracy=detacc,cache_ms=old.cache_time(e,x),deploy_bytes=sum(p.numel()*p.element_size() for p in e.parameters())+sum(p.numel()*p.element_size() for p in e.buffers()),peak_tensor_bytes=old.memory(e,x,y,seed) if profile else None)
    for k in fixed[0]:row['fixed_'+k]=float(np.median([r[k] for r in fixed]))
    for budget in (2,8):
        rr=[old.evaluate(e,x,y,70000+seed*100+j,budget_ms=budget) for j in range(5)]
        for k in rr[0]:row[f'budget{budget}_{k}']=float(np.mean([r[k] for r in rr]))
    return row
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--task',required=True,choices=TASKS);ap.add_argument('--seeds',required=True);ap.add_argument('--models',default=','.join(SCREEN));ap.add_argument('--out',required=True);ap.add_argument('--ms',type=float,default=800);ap.add_argument('--profile',action='store_true');a=ap.parse_args()
    with open(a.out,'w',newline='') as f:
        writer=None
        for seed in map(int,a.seeds.split(',')):
            x,y,xt,yt=data(seed,a.task);kinds=a.models.split(',');random.Random(9100+seed).shuffle(kinds)
            for kind in kinds:
                m=make(kind,seed);p=sum(p.numel() for p in m.parameters());assert p<=2832,(kind,p)
                steps,ms=train(m,x,y,seed,a.ms);m.eval();row=dict(task=a.task,seed=seed,model=kind,params=p,train_steps=steps,train_ms=ms)
                row.update(evaluate(m,xt,yt,seed,a.profile))
                if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                writer.writerow(row);f.flush();print(a.task,seed,kind,p,steps,round(row['budget8_coverage'],2),round(row['fixed_coverage'],2),flush=True)
if __name__=='__main__':main()
