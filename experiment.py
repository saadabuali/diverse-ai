"""Experiment 012: paired CPU-only training and decoding. All timings process CPU."""
import v11 as v
from v11 import torch,nn,F,np,math,time,csv,argparse
import itertools,random,json
from pathlib import Path
old=v.old
TASKS=['factorial','entangled','interaction','routes']
MODELS=['dense_same','dense_matched','learned7','orth_reg','compact7','compact_dense','fused7','fusedcompact','fused_orthinit']
DECODERS=['iid','stratified','structured','stream']
D,K=12,8
BF=old.BITS.float()
# Fixed grid terrain toll groups: each edge has one of 12 toll categories, plus a fixed base toll.
# All monotone paths from (0,0) to (6,6) have exactly six right moves.
rng=np.random.default_rng(12345)
edgegroup=rng.integers(0,12,size=(7,7,2)); edgebase=rng.uniform(0,.3,size=(7,7,2))
routebits=[]; routecounts=[]; routebase=[]
for rr in itertools.combinations(range(12),6):
    bits=np.zeros(12,dtype=np.float32);bits[list(rr)]=1
    i=j=0;counts=np.zeros(12,dtype=np.float32);base=0.
    for bit in bits.astype(int):
        counts[edgegroup[i,j,bit]]+=1;base+=edgebase[i,j,bit]
        if bit:i+=1
        else:j+=1
    routebits.append(bits);routecounts.append(counts);routebase.append(base)
RB=torch.tensor(np.array(routebits));RC=torch.tensor(np.array(routecounts));RBASE=torch.tensor(routebase,dtype=torch.float32)
RID=(RB@BF).long()
def route_data(seed):
    g=torch.Generator().manual_seed(22000+seed)
    x=torch.rand(old.NTRAIN+old.NTEST,D,generator=g)*2-1
    cost=(x+1.1)@RC.T+RBASE
    ix=cost.topk(8,largest=False).indices;y=RB[ix];order=torch.rand(len(x),K,generator=g).argsort(-1);y=y.gather(1,order[:,:,None].expand(-1,-1,D))
    return x[:old.NTRAIN],y[:old.NTRAIN],x[old.NTRAIN:],y[old.NTRAIN:]
class Fused(v.Learned):
    def forward(self,x):
        w,b=self.effective();return F.linear(self.enc(x),w,b).reshape(-1,K,D)
def make(kind,seed):
    if kind not in ['fused7','fusedcompact','fused_orthinit','compact_orthinit']:return v.make(kind,seed)
    torch.manual_seed(1000+seed);m=Fused(kind in ('fusedcompact','compact_orthinit'))
    if kind in ('fused_orthinit','compact_orthinit'):
        with torch.no_grad():
            w,b=m.effective();w=w.reshape(K,D,-1);b=b.reshape(K,D)
            # Change the factorization but preserve effective initial logits exactly.
            c=v.Q[:,1:]*math.sqrt(8);M=torch.cat([torch.ones(K,1),c],1);inv=torch.linalg.inv(M)
            m.basis.weight.copy_(torch.einsum('rk,kdh->rdh',inv,w).reshape_as(m.basis.weight));m.basis.bias.copy_((inv@b).flatten());m.codes.copy_(c)
    return m
# 32 subsets of the five least confident bits; each mode's candidates sorted by log-probability.
SUB=((torch.arange(32)[:,None]>>torch.arange(5))&1).float()
@torch.inference_mode()
def decode(m,x,y,seed,kind,budget=None,attempts=None,block=8):
    g=torch.Generator().manual_seed(seed);t=time.process_time_ns()
    logits=m(x); target=(y@BF).long(); seen=torch.zeros(len(x),K,dtype=torch.bool); rows=torch.arange(len(x))[:,None]
    correct=count=attempted=0;hist=[]
    if kind=='structured':
        a,ix=logits.abs().topk(5,dim=-1,largest=False,sorted=True)
        # all subsets in order of increasing negative log-probability cost
        order=(a@SUB.T).argsort(-1)
        flips=((2.**ix.float())@SUB.T).long().gather(-1,order)
        base=((logits>0).float()@BF).long()
        cand=(base[:,:,None]^flips).transpose(1,2).reshape(len(x),-1)
    elif kind=='stream':
        ix=logits.abs().topk(5,dim=-1,largest=False,sorted=True).indices
        flipweights=1 << ix; base=((logits>0).float()@BF).long(); current=base.clone()
    else:probs=logits.sigmoid()
    while True:
        if attempts is not None and count>=attempts:break
        if budget is not None and (time.process_time_ns()-t)/1e6>=budget:break
        if kind in ('structured','stream') and count>=256:break
        b=block if attempts is None else min(block,attempts-count)
        if kind=='structured':ids=cand[:,count:count+b];b=ids.shape[1]
        elif kind=='stream':
            assert b==8
            r=count//8
            if r:current=current ^ flipweights[:,:, (r & -r).bit_length()-1]
            ids=current
        else:
            modes=torch.randint(K,(len(x),b),generator=g) if kind=='iid' else (torch.arange(count,count+b)[None,:]+torch.arange(len(x))[:,None])%K
            ids=((torch.rand(len(x),b,D,generator=g)<probs[rows,modes]).float()@BF).long()
        hit=ids[:,:,None]==target[:,None,:];newseen=seen|hit.any(1);nc=int(hit.any(-1).sum());attempted+=b
        if budget is not None and (time.process_time_ns()-t)/1e6>budget:break
        seen=newseen;correct+=nc;count+=b
    return dict(cov=100*float(seen.float().mean()),unique=float(seen.sum(-1).float().mean()),accuracy=correct/(len(x)*count) if count else 0.,attempts=count,attempted=attempted,ms=(time.process_time_ns()-t)/1e6)
@torch.inference_mode()
def memory(m,x,y,seed,kind):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as p:decode(m,x,y,seed,kind,attempts=32)
    live=peak=0
    for e in sorted(p.events(),key=lambda e:e.time_range.start):
        live+=e.self_cpu_memory_usage;peak=max(peak,live)
    return peak
@torch.inference_mode()
def classical(x,y,budget=8):
    t=time.process_time_ns();pred=(x+1.1)@RC.T+RBASE;ids=RID[pred.topk(8,largest=False).indices];target=(y@BF).long();hit=(ids[:,:,None]==target[:,None,:]);cov=100*float(hit.any(1).float().mean());acc=float(hit.any(-1).float().mean());ms=(time.process_time_ns()-t)/1e6
    return dict(cov=cov if ms<=budget else 0.,ms=ms,accuracy=acc if ms<=budget else 0.,attempts=8 if ms<=budget else 0)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--task',choices=TASKS,required=True);ap.add_argument('--seeds',required=True);ap.add_argument('--models',default=','.join(MODELS));ap.add_argument('--out',required=True);ap.add_argument('--ms',type=float,default=800);ap.add_argument('--profile',action='store_true');ap.add_argument('--decoders',default=','.join(DECODERS));a=ap.parse_args()
    with open(a.out,'w',newline='') as f:
        writer=None
        for seed in map(int,a.seeds.split(',')):
            x,y,xt,yt=route_data(seed) if a.task=='routes' else v.data(seed,a.task)
            kinds=a.models.split(',');random.Random(123+seed).shuffle(kinds)
            for kind in kinds:
                m=make(kind,seed);p=sum(z.numel() for z in m.parameters());assert p<=2832,(kind,p)
                steps,ms=v.train(m,x,y,seed,a.ms);m.eval()
                e=v.Expanded(m) if isinstance(m,(v.Learned,v.Orth)) else m
                with torch.inference_mode():eq=float((m(xt)-e(xt)).abs().max());assert eq<1e-4
                legacy_mem=old.memory(e,xt,yt,seed) if a.profile and seed==int(a.seeds.split(',')[0]) else None
                decoder_order=a.decoders.split(',');random.Random(20000+seed).shuffle(decoder_order)
                for dk in decoder_order:
                    for _ in range(2):decode(e,xt,yt,1,dk,attempts=32)
                    r=dict(task=a.task,seed=seed,model=kind,decoder=dk,params=p,train_steps=steps,train_ms=ms,logit_error=eq,deploy_bytes=sum(z.numel()*z.element_size() for z in itertools.chain(e.parameters(),e.buffers())))
                    fixed=[decode(e,xt,yt,50000+seed,dk,attempts=32) for j in range(3)]
                    for k in fixed[0]:r['fixed_'+k]=float(np.median([z[k] for z in fixed]))
                    for bud in (4,8):
                        rs=[decode(e,xt,yt,60000+seed*100+j,dk,budget=bud) for j in range(3)]
                        for k in rs[0]:r[f'b{bud}_{k}']=float(np.mean([z[k] for z in rs]))
                    r['peak_tensor_bytes']=memory(e,xt,yt,seed,dk) if a.profile and seed==int(a.seeds.split(',')[0]) else None
                    r['legacy_peak_tensor_bytes']=legacy_mem
                    if writer is None:writer=csv.DictWriter(f,fieldnames=list(r));writer.writeheader()
                    writer.writerow(r);f.flush();print(a.task,seed,kind,dk,steps,round(r['b8_cov'],2),round(r['fixed_cov'],2),flush=True)
            if a.task=='routes':
                for _ in range(2):classical(xt,yt)
                cl=[classical(xt,yt) for _ in range(5)];print('CLASSICAL',seed,json.dumps(cl),flush=True)
if __name__=='__main__':main()
