import experiment as e
from experiment import v,torch,nn,F,np,math,time,csv,argparse,random,itertools
from pathlib import Path
old=e.old
class Shallow(e.Fused):
    def __init__(self):
        nn.Module.__init__(self);self.enc=nn.Sequential(nn.Linear(12,11),nn.Tanh());self.basis=nn.Linear(11,96);self.codes=nn.Parameter(torch.randn(8,7)*.5);self.reg=False
        with torch.no_grad():
            w,b=self.effective();w=w.reshape(8,12,-1);b=b.reshape(8,12);c=v.Q[:,1:]*math.sqrt(8);M=torch.cat([torch.ones(8,1),c],1);inv=torch.linalg.inv(M)
            self.basis.weight.copy_(torch.einsum('rk,kdh->rdh',inv,w).reshape_as(self.basis.weight));self.basis.bias.copy_((inv@b).flatten());self.codes.copy_(c)
class ShallowDense(v.Dense):
    def __init__(self):
        nn.Module.__init__(self);self.enc=nn.Sequential(nn.Linear(12,11),nn.Tanh());self.out=nn.Linear(11,96)
def make(k,seed):
    if k.startswith('shallow'):
        torch.manual_seed(1000+seed);m=Shallow()
        if k in ('shallow_dense','shallow_dense_fast'):
            d=ShallowDense();d.enc.load_state_dict(m.enc.state_dict())
            with torch.no_grad():w,b=m.effective();d.out.weight.copy_(w);d.out.bias.copy_(b)
            return d
        return m
    return e.make({'compact_fast':'compact_orthinit','compact_balance':'compact_orthinit','compact_dense_fast':'compact_dense','dense_fast':'dense_matched'}.get(k,k),seed)
def train(m,x,y,seed,ms,k):
    opt=torch.optim.Adam(m.parameters(),lr=.006 if k.endswith('fast') else .003,foreach=True);g=torch.Generator().manual_seed(90000+seed);t=time.process_time_ns();steps=0
    while not steps or (time.process_time_ns()-t)/1e6<ms:
        ix=torch.randint(len(x),(old.BATCH,),generator=g);opt.zero_grad(set_to_none=True);logits=m(x[ix]);loss=old.nll(logits,y[ix])
        if k=='compact_balance':
            logp=y[ix]@logits.transpose(-1,-2)-F.softplus(logits).sum(-1)[:,None,:]
            with torch.no_grad():
                a=logp.detach()
                for _ in range(3):a=a-a.logsumexp(-1,keepdim=True);a=a-a.logsumexp(-2,keepdim=True)
                a=a.softmax(-1)
            loss=.5*loss-.5*(a*logp).sum(-1).mean()
        loss.backward();opt.step();steps+=1
    return steps,(time.process_time_ns()-t)/1e6
GRAY=[tuple(j for j in range(5) if ((i^(i>>1))>>j)&1) for i in range(32)]
WIDE=[()]+[(j,) for j in range(12)]+list(itertools.combinations(range(6),2))+[(0,1,2),(0,1,3),(0,2,3),(1,2,3)]
SCHEDULE={name:torch.tensor([[int(j in s) for j in range(12)] for s in patterns],dtype=torch.float32) for name,patterns in [('blockgray',GRAY),('wide',WIDE)]}
@torch.inference_mode()
def decode(m,x,y,kind,budget=None,attempts=None,blockrounds=4):
    if kind=='stream':return e.decode(m,x,y,0,'stream',budget=budget,attempts=attempts)
    t=time.process_time_ns();logits=m(x);target=(y@e.BF).long();seen=torch.zeros(len(x),8,dtype=torch.bool)
    base=((logits>0).float()@e.BF).long();ix=logits.abs().argsort(-1);weights=(1<<ix).float();correct=count=attempted=0
    for start in range(0,32,blockrounds):
        if budget is not None and (time.process_time_ns()-t)/1e6>=budget:break
        if attempts is not None and count>=attempts:break
        end=min(start+blockrounds,32,start+(attempts-count)//8 if attempts is not None else 32)
        flips=(weights@SCHEDULE[kind][start:end].T).long();ids=(base[:,:,None]^flips).transpose(1,2).reshape(len(x),-1)
        hit=ids[:,:,None]==target[:,None,:];newseen=seen|hit.any(1);nc=int(hit.any(-1).sum());attempted+=ids.shape[1]
        if budget is not None and (time.process_time_ns()-t)/1e6>budget:break
        seen=newseen;correct+=nc;count+=ids.shape[1]
    return dict(cov=100*float(seen.float().mean()),unique=float(seen.sum(-1).float().mean()),accuracy=correct/(len(x)*count) if count else 0.,attempts=count,attempted=attempted,ms=(time.process_time_ns()-t)/1e6)
@torch.inference_mode()
def memory(m,x,y,kind):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as p:decode(m,x,y,kind,attempts=32)
    live=peak=0
    for event in sorted(p.events(),key=lambda q:q.time_range.start):live+=event.self_cpu_memory_usage;peak=max(peak,live)
    return peak
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--task',required=True,choices=e.TASKS);ap.add_argument('--seeds',required=True);ap.add_argument('--models',required=True);ap.add_argument('--out',required=True);ap.add_argument('--stage',choices=['screen','validation'],required=True);a=ap.parse_args()
    rows=[];seeds=list(map(int,a.seeds.split(',')))
    for seed in seeds:
        x,y,xt,yt=e.route_data(seed) if a.task=='routes' else v.data(seed,a.task);kinds=a.models.split(',');random.Random(177+seed).shuffle(kinds)
        for label in kinds:
            k=label.removesuffix('_half');full=k in ('dense_matched','dense_fast','fused_orthinit');budget=800 if full and not label.endswith('_half') else 400
            m=make(k,seed);p=sum(z.numel() for z in m.parameters());steps,ms=train(m,x,y,seed,budget,k);m.eval();ex=v.Expanded(m) if isinstance(m,v.Learned) else m
            with torch.inference_mode():eq=float((m(xt)-ex(xt)).abs().max());assert eq<1e-4
            for dk in ('stream','blockgray','wide'):
                for _ in range(2):decode(ex,xt,yt,dk,attempts=32)
                r=dict(task=a.task,seed=seed,model=label,decoder=dk,params=p,deploy_bytes=sum(z.numel()*z.element_size() for z in itertools.chain(ex.parameters(),ex.buffers())),train_budget=budget,train_steps=steps,train_ms=ms,logit_error=eq)
                for name,kwargs in [('fixed',dict(attempts=32)),('all',dict(attempts=256)),('b4',dict(budget=4)),('b8',dict(budget=8))]:
                    reps=[decode(ex,xt,yt,dk,**kwargs) for _ in range(3)]
                    for key in reps[0]:r[name+'_'+key]=float(np.mean([z[key] for z in reps]))
                r['peak_tensor_bytes']=memory(ex,xt,yt,dk) if a.stage=='validation' and seed==seeds[0] else None;rows.append(r)
            print(a.task,seed,label,p,steps,[(z['decoder'],round(z['b4_cov'],2)) for z in rows[-3:]],flush=True)
        tmp=Path(a.out+'.tmp');f=tmp.open('w',newline='');w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);f.close();tmp.replace(a.out)
if __name__=='__main__':main()
