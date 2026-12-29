"""Experiment 015: normalized local joint distributions, shared decoder controls."""
import experiment14 as p
from experiment14 import torch,nn,F,np,math,time,csv,random,argparse,e,v,old
from pathlib import Path
from collections import Counter,defaultdict
from sklearn.datasets import load_digits
import itertools
D,K=12,8
TASKS=['factorial','entangled','interaction','routes','digits']
SCREEN=['dense_rms','dense_adam','dense_ada','densewide_rms','scn','pair_static_rms','pair_static_adam','pair_input_rms','triple_static_rms']
TRAIN_MS=250.; BUDGET=4.
BF=old.BITS.long()
class Joint(nn.Module):
    def __init__(self,base,group,kind):
        super().__init__();self.enc=base.enc;self.out=base.out;self.group=group;self.kind=kind
        self.edges=list(itertools.combinations(range(group),2));self.ng=12//group;self.ne=len(self.edges)
        if kind=='input':self.extra=nn.Linear(11,self.ng*self.ne);nn.init.zeros_(self.extra.weight);nn.init.zeros_(self.extra.bias)
        else:self.extra=nn.Parameter(torch.zeros(8,self.ng,self.ne))
    def parts(self,x):
        h=self.enc(x);u=self.out(h).reshape(-1,8,self.ng,self.group)
        j=self.extra(h).reshape(-1,1,self.ng,self.ne) if self.kind=='input' else self.extra[None,:,:,:]
        return u,j
    def forward(self,x):return self.parts(x)
    def loss(self,x,y):
        u,j=self.parts(x);t=y.reshape(len(x),-1,self.ng,self.group)
        prod=torch.stack([t[...,a]*t[...,b] for a,b in self.edges],-1)
        z=table(u,j,self.group).logsumexp(-1).sum(-1)
        lp=y@u.flatten(-2).transpose(-1,-2)+prod.flatten(-2)@j.expand(len(x),8,-1,-1).flatten(-2).transpose(-1,-2)-z[:,None,:]
        return -(lp.logsumexp(-1)-math.log(8)).mean()
STATES={g:((torch.arange(2**g)[:,None]>>torch.arange(g))&1).float() for g in (1,2,3)}
CROSS={g:torch.stack([STATES[g][:,a]*STATES[g][:,b] for a,b in itertools.combinations(range(g),2)],-1) for g in (2,3)}
def table(u,j,g):
    t=u@STATES[g].T
    return t if j is None else t+j@CROSS[g].T

def make(k,seed):
    if k=='scn':return p.make('scn6',seed)
    if k.startswith('full'):return p.make('full_adam12',seed)
    base=p.make('rms6',seed)
    if k.startswith('densewide'):
        torch.manual_seed(1000+seed);base.enc=nn.Sequential(nn.Linear(12,12),nn.Tanh());base.out=nn.Linear(12,96)
    if k.startswith('pair'):return Joint(base,2,'input' if 'input' in k else 'static')
    if k.startswith('triple'):return Joint(base,3,'static')
    return base

def opt(m,k):
    if k=='scn':return torch.optim.Adam(m.parameters(),lr=.006,foreach=True)
    if k.endswith('ada'):return torch.optim.Adafactor(m.parameters(),lr=.03)
    if k.endswith('adam'):return torch.optim.Adam(m.parameters(),lr=.012,foreach=True)
    return torch.optim.RMSprop(m.parameters(),lr=.006,alpha=.99,foreach=True)

def loss(m,x,y):return m.loss(x,y) if isinstance(m,Joint) else old.nll(m(x),y)

def train(m,x,y,seed,k,ms):
    o=opt(m,k);gen=torch.Generator().manual_seed(90000+seed);t=time.process_time_ns();n=0
    while not n or (time.process_time_ns()-t)/1e6<ms:
        ix=torch.randint(len(x),(64,),generator=gen);o.zero_grad(set_to_none=True);l=loss(m,x[ix],y[ix]);l.backward();o.step();n+=1
    return n,(time.process_time_ns()-t)/1e6,p.state_bytes(o)

def digits(seed):
    ds=load_digits();a=(ds.images>=8).astype(np.int64);lab=ds.target
    x=np.concatenate([np.eye(10)[lab],a[:,1,3,None],a[:,6,4,None]],1).astype(np.float32)
    y=a[:,2:5,2:6].reshape(-1,12);ids=y@(2**np.arange(12));key=lab*4+2*a[:,1,3]+a[:,6,4]
    perm=np.random.default_rng(85000+seed).permutation(len(x));tr,te=perm[:1257],perm[1257:]
    freq=defaultdict(Counter);refs=defaultdict(set);sample={}
    for i in tr:freq[key[i]][int(ids[i])]+=1
    for i in te:refs[key[i]].add(int(ids[i]));sample[key[i]]=i
    keys=sorted(k for k,s in refs.items() if len(s)>=2 and k in freq)
    t=torch.full((len(keys),max(map(lambda k:len(refs[k]),keys))),-1,dtype=torch.long)
    for j,k in enumerate(keys):t[j,:len(refs[k])]=torch.tensor(sorted(refs[k]))
    # held-out references are empirical, not exhaustive ground truth.
    lookup=[torch.tensor([a for a,b in freq[k].most_common()],dtype=torch.long) for k in keys]
    return torch.tensor(x[tr]),torch.tensor(y[tr,None,:],dtype=torch.float32),torch.tensor(x[[sample[k] for k in keys]]),t,lookup

def data(seed,task):
    if task=='digits':return digits(seed)
    x,y,xt,yt=e.route_data(seed) if task=='routes' else v.data(seed,task)
    return x,y,xt,(yt.long()@BF),None

@torch.inference_mode()
def decode(m,x,target,kind,attempts=256,budget=None):
    t=time.process_time_ns();n=len(x);seen=torch.zeros_like(target,dtype=torch.bool);valid=target>=0
    if isinstance(m,Joint):u,j=m.parts(x);g=m.group;tab=table(u,j,g)
    else:
        z=m(x);g=1 if kind=='bit' else 2 if kind=='pair' else 3
        u=z.reshape(n,8,12//g,g);tab=table(u,None,g) if g>1 else None
    G=12//g
    if g==1:
        # equivalent to previous Gray-code decoder; cheapest five independent flips.
        logits=u.squeeze(-1);ix=logits.abs().topk(5,dim=-1,largest=False,sorted=True).indices
        fw=1<<ix;current=((logits>0).long()@BF)
    else:
        vals,states=tab.sort(-1,descending=True)
        # Each local categorical state is ordered by probability; rank bits allow
        # access to more than two states per group without storing candidate bank.
        costs=(vals[...,0,None]-vals[...,torch.tensor([1<<i for i in range(g)])]).flatten(-2)
        ix=costs.topk(5,dim=-1,largest=False,sorted=True).indices;gi=ix//g;rb=1<<(ix%g)
        current=(states[...,0]@(1<<torch.arange(0,12,g)))
        if g==2:
            # Every permutation of four two-bit symbols is affine over GF(2).
            # Map local rank-bit toggles to fixed output XOR masks.
            delta=(states[...,1:3]^states[...,0,None]) << (2*torch.arange(G)[None,None,:,None])
            fw=delta.flatten(-2).gather(-1,ix)
        else:ranks=torch.zeros(n,8,G,dtype=torch.long)
    count=correct=0;attempted=0
    for r in range(min(32,attempts//8)):
        if budget is not None and (time.process_time_ns()-t)/1e6>=budget:break
        if r:
            k=(r&-r).bit_length()-1
            if g<=2:current=current^fw[...,k]
            else:
                ixg=gi[...,k,None];oldrank=ranks.gather(-1,ixg);newrank=oldrank^rb[...,k,None]
                st=states.gather(-2,ixg[...,None].expand(-1,-1,-1,2**g)).squeeze(-2)
                change=(st.gather(-1,oldrank)^st.gather(-1,newrank)).squeeze(-1)
                current=current^(change<<(gi[...,k]*g));ranks.scatter_(-1,ixg,newrank)
        hit=current[:,:,None]==target[:,None,:];new=seen|hit.any(1);nc=int(hit.any(-1).sum());attempted+=8
        if budget is not None and (time.process_time_ns()-t)/1e6>budget:break
        seen=new;correct+=nc;count+=8
    hits=seen.sum(1);return dict(cov=100*float((hits/valid.sum(1)).mean()),unique=float(hits.float().mean()),accuracy=correct/(n*count) if count else 0.,attempts=count,attempted=attempted,ms=(time.process_time_ns()-t)/1e6)

@torch.inference_mode()
def lookup_eval(lookup,t,attempts=256,budget=None):
    start=time.process_time_ns();cov=[];uni=[];correct=0;count=0
    for a,b in zip(lookup,t):
        a=a[:attempts];h=(a[:,None]==b[None,:]);n=int(h.any(0).sum());uni.append(n);cov.append(n/int((b>=0).sum()));correct+=n;count+=len(a)
    ms=(time.process_time_ns()-start)/1e6
    return dict(cov=100*np.mean(cov) if budget is None or ms<=budget else 0.,unique=np.mean(uni) if budget is None or ms<=budget else 0.,accuracy=correct/count if count else 0.,attempts=count/len(t),attempted=count/len(t),ms=ms)

def profile(m,x,t,kind):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as q:decode(m,x,t,kind,attempts=32)
    live=peak=0
    for ev in sorted(q.events(),key=lambda ev:ev.time_range.start):live+=ev.self_cpu_memory_usage;peak=max(peak,live)
    return peak

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--task',choices=TASKS,required=True);ap.add_argument('--seeds',required=True);ap.add_argument('--models',default=','.join(SCREEN));ap.add_argument('--out',required=True);ap.add_argument('--profile',action='store_true');ap.add_argument('--validation',action='store_true');a=ap.parse_args();rows=[]
    seeds=list(map(int,a.seeds.split(',')));kinds=a.models.split(',')
    for k in kinds:
        m=make(k,0);train(m,torch.randn(64,12),torch.randint(2,(64,8,12)).float(),0,k,1)
    for seed in seeds:
        x,y,xt,t,lookup=data(seed,a.task);order=kinds.copy();random.Random(seed+15000).shuffle(order)
        for k in order:
            m=make(k,seed);params=sum(q.numel() for q in m.parameters());ms=500 if k.startswith('full') else TRAIN_MS
            steps,elapsed,mem=train(m,x,y,seed,k,ms);m.eval();ex=v.Expanded(m) if isinstance(m,v.Learned) else m
            dks=['joint'] if isinstance(m,Joint) else (['bit','pair','triple'] if not a.validation or k in ('dense_rms','densewide_rms') else ['bit'])
            for dk in dks:
                for _ in range(2):decode(ex,xt,t,dk,attempts=32)
                r=dict(task=a.task,seed=seed,model=k,decoder=dk,params=params,deploy_bytes=sum(q.numel()*q.element_size() for q in itertools.chain(ex.parameters(),ex.buffers())),train_steps=steps,train_ms=elapsed,train_budget=ms,optimizer_state_bytes=mem,contexts=len(xt),references=int((t>=0).sum()))
                for tag,kw in [('f32',dict(attempts=32)),('f256',dict(attempts=256)),('b4',dict(budget=4)),('b8',dict(budget=8))]:
                    rr=[decode(ex,xt,t,dk,**kw) for _ in range(2)]
                    for z in rr[0]:r[tag+'_'+z]=float(np.mean([q[z] for q in rr]))
                r['peak_tensor_bytes']=profile(ex,xt,t,dk) if a.profile and seed==seeds[0] else None;rows.append(r)
            print(a.task,seed,k,params,steps,[(r['decoder'],round(r['f256_cov'],2),round(r['b4_cov'],2)) for r in rows[-len(dks):]],flush=True)
        if lookup is not None:
            r=dict(task=a.task,seed=seed,model='empirical_lookup',decoder='lookup',params=0,deploy_bytes=sum(z.numel()*z.element_size() for z in lookup),train_steps=0,train_ms=0,train_budget=0,optimizer_state_bytes=0,contexts=len(xt),references=int((t>=0).sum()))
            for tag,kw in [('f32',dict(attempts=32)),('f256',dict(attempts=256)),('b4',dict(budget=4)),('b8',dict(budget=8))]:
                for z,val in lookup_eval(lookup,t,**kw).items():r[tag+'_'+z]=val
            r['peak_tensor_bytes']=None;rows.append(r)
        tmp=Path(a.out+'.tmp');f=tmp.open('w',newline='');w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);f.close();tmp.replace(a.out)
if __name__=='__main__':main()
