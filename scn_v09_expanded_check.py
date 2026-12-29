"""Supplemental matched-weight SCN expansion check. Separate CPU-time training rerun."""
import scn_v08_experiment as old
from scn_v08_experiment import torch,np,csv,argparse,Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('--task',required=True,choices=['factorial','entangled']); p.add_argument('--out',default='.'); a=p.parse_args(); out=Path(a.out)
    with open(out/'expanded_check.csv','w',newline='') as f:
        wr=None
        for seed in range(10):
            x,y,xt,yt=old.data(seed,a.task); torch.manual_seed(1000+seed); m=old.Model('scn'); steps,ms,loss=old.train(m,x,y,seed,800,None); m.eval()
            with torch.inference_mode(): err=float((m(xt)-m.scn_expanded(xt)).abs().max())
            for expanded in np.random.default_rng(seed).permutation([False,True]):
                for _ in range(3): old.evaluate(m,xt,yt,123,attempts=32,expanded=expanded)
                fixed=[old.evaluate(m,xt,yt,60000+seed,attempts=32,expanded=expanded) for _ in range(7)]
                rr=[old.evaluate(m,xt,yt,70000+seed*100+j,budget_ms=8,expanded=expanded) for j in range(9)]
                row=dict(task=a.task,seed=seed,expanded=bool(expanded),steps=steps,train_ms=ms,max_error=err,cache_ms=old.cache_time(m,xt,expanded),fixed_coverage=fixed[0]['coverage'],fixed_cpu_ms=float(np.median([z['cpu_ms'] for z in fixed])),budget8_coverage=float(np.mean([z['coverage'] for z in rr])),budget8_attempts=float(np.mean([z['attempts'] for z in rr])))
                if wr is None: wr=csv.DictWriter(f,fieldnames=list(row)); wr.writeheader()
                wr.writerow(row); f.flush(); print(row,flush=True)
if __name__=='__main__': main()
