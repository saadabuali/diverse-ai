"""Post-hoc half-budget compression diagnostic; same fresh seeds, two compact models."""
import experiment as e
from experiment import old,torch,np,csv,argparse
p=argparse.ArgumentParser();p.add_argument('--task',required=True,choices=e.TASKS);p.add_argument('--out',required=True);a=p.parse_args()
with open(a.out,'w',newline='') as f:
    writer=None
    for seed in range(100,110):
        x,y,xt,yt=e.data(seed,a.task)
        for kind in np.random.default_rng(seed).permutation(['compact7','compact_dense']):
            m=e.make(kind,seed);steps,ms=e.train(m,x,y,seed,400);m.eval();d=e.Expanded(m) if isinstance(m,e.Learned) else m
            for _ in range(2):old.evaluate(d,xt,yt,123,attempts=32)
            r=[old.evaluate(d,xt,yt,70000+seed*100+j,budget_ms=4) for j in range(5)]
            row=dict(task=a.task,seed=seed,model=kind,params=sum(p.numel() for p in m.parameters()),train_steps=steps,train_ms=ms,deploy_bytes=sum(p.numel()*p.element_size() for p in d.parameters())+sum(p.numel()*p.element_size() for p in d.buffers()))
            row.update({f'budget4_{k}':float(np.mean([v[k] for v in r])) for k in r[0]})
            if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
            writer.writerow(row);f.flush();print(a.task,seed,kind,row['budget4_coverage'],flush=True)
