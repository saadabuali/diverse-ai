import experiment15 as prev
from experiment15 import torch,F,np,time,csv,random,argparse,p,old
from pathlib import Path
SCREEN=['direct','marginal','sampled','mode25','mode50','mode75']
def build(seed,full=False):return prev.make('full_rms' if full else 'densewide_rms',seed)
def ms(t):return (time.process_time_ns()-t)/1e6
def train(m,x,y,seed,budget,kind='direct',prob=None,samples=None):
    start=time.process_time_ns();o=torch.optim.RMSprop(m.parameters(),lr=.006,alpha=.99,foreach=True);g=torch.Generator().manual_seed(seed+90000);n=0
    while not n or ms(start)<budget:
        ix=torch.randint(len(x),(64,),generator=g);o.zero_grad(set_to_none=True);z=m(x[ix]);sup=old.nll(z,y[ix]);loss=sup
        if kind=='marginal':loss=.5*sup+.5*F.binary_cross_entropy(z.sigmoid().mean(1),prob[ix].mean(1),reduction='none').sum(-1).mean()
        elif kind=='sampled':loss=.5*sup+.5*old.nll(z,samples[ix])
        elif kind.startswith('mode'):
            a=int(kind[4:])/100;loss=(1-a)*sup+a*F.binary_cross_entropy_with_logits(z,prob[ix],reduction='none').sum(-1).mean()
        loss.backward();o.step();n+=1
    return n,ms(start),p.state_bytes(o)
def bytes_(m):return sum(z.numel()*z.element_size() for z in m.parameters())
@torch.no_grad()
def cache(m,x,seed):
    t=time.process_time_ns();prob=m(x).sigmoid();samples=(torch.rand(prob.shape,generator=torch.Generator().manual_seed(seed+33333))<prob).float();return prob,samples,ms(t)
def evaluate(m,xt,t,prof):
    prev.decode(m,xt,t,'bit',attempts=32);r={}
    for tag,kw in [('f32',dict(attempts=32)),('f256',dict(attempts=256)),('b4',dict(budget=4)),('b8',dict(budget=8))]:
        runs=[prev.decode(m,xt,t,'bit',**kw) for _ in range(2)]
        for k in runs[0]:r[tag+'_'+k]=float(np.mean([a[k] for a in runs]))
    r['peak_inference_tensor_bytes']=prev.profile(m,xt,t,'bit') if prof else None
    return r
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['screen','validation'],required=True);ap.add_argument('--winner',default='mode50');ap.add_argument('--out',required=True);ap.add_argument('--task',choices=prev.TASKS);ap.add_argument('--seeds');a=ap.parse_args();seeds=range(801,804) if a.stage=='screen' else range(901,911);seeds=list(map(int,a.seeds.split(','))) if a.seeds else seeds;rows=[]
    for k in SCREEN:train(build(0),torch.randn(64,12),torch.rand(64,8,12).round(),0,1,k,torch.rand(64,8,12),torch.rand(64,8,12).round())
    for seed in seeds:
        for task in [a.task] if a.task else prev.TASKS:
            x,y,xt,t,lookup=prev.data(seed,task);tt=build(seed,True);ts,tm,tmem=train(tt,x,y,seed,500);tt.eval();probs,samples,cm=cache(tt,x,seed);total_teacher=tm+cm;tb=bytes_(tt);cb=probs.numel()*probs.element_size();sb=samples.numel()*samples.element_size()
            models=SCREEN.copy() if a.stage=='screen' else ['direct','marginal','sampled',a.winner,'direct_total','teacher','full_total'];models=list(dict.fromkeys(models));random.Random(seed+123).shuffle(models)
            for k in models:
                distilled=k in ('marginal','sampled') or k.startswith('mode');full=k in ('teacher','full_total');b=250+total_teacher if k.endswith('total') else 250
                if k=='teacher':m=tt;n,elapsed,mem=ts,tm,tmem
                else:
                    m=build(seed,full);n,elapsed,mem=train(m,x,y,seed,b,k if distilled else 'direct',probs,samples);m.eval()
                r=dict(stage=a.stage,task=task,seed=seed,model=k,params=sum(z.numel() for z in m.parameters()),weight_bytes=bytes_(m),student_ms=elapsed,student_steps=n,optimizer_state_bytes=mem,teacher_ms=tm if distilled else 0.,target_ms=cm if distilled else 0.,total_train_ms=elapsed+(total_teacher if distilled else 0.),teacher_weight_bytes=tb if distilled else 0,teacher_optimizer_bytes=tmem if distilled else 0,cache_bytes=(sb if k=='sampled' else cb) if distilled else 0,contexts=len(xt),references=int((t>=0).sum()))
                r.update(evaluate(m,xt,t,a.stage=='validation' and seed==901));rows.append(r);print(seed,task,k,n,round(r['f256_cov'],2),round(r['b4_cov'],2),flush=True)
            if lookup is not None:
                r=dict(stage=a.stage,task=task,seed=seed,model='lookup',params=0,weight_bytes=sum(z.numel()*z.element_size() for z in lookup),student_ms=0,student_steps=0,optimizer_state_bytes=0,teacher_ms=0,target_ms=0,total_train_ms=0,teacher_weight_bytes=0,teacher_optimizer_bytes=0,cache_bytes=0,contexts=len(xt),references=int((t>=0).sum()))
                for tag,kw in [('f32',dict(attempts=32)),('f256',dict(attempts=256)),('b4',dict(budget=4)),('b8',dict(budget=8))]:
                    for key,val in prev.lookup_eval(lookup,t,**kw).items():r[tag+'_'+key]=val
                r['peak_inference_tensor_bytes']=None;rows.append(r)
            path=Path(a.out);tmp=path.with_suffix('.tmp');f=tmp.open('w',newline='');w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);f.close();tmp.replace(path)
if __name__=='__main__':main()
