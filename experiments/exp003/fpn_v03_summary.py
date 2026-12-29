import json,statistics as st,math
from pathlib import Path
import torch
import floating_phase_experiment as e
import time
p=Path(__file__).parent
v=json.loads((p/'fpn_v03_results.json').read_text()); old=json.loads((p/'fpn_v02_results.json').read_text())
rows=v['rows']; methods=sorted(set((r['kind'],r['impl']) for r in rows)); summary={}
for regime in ['fixed_steps','matched_train_cpu']:
    data={(k,i):sorted([r for r in rows if (r['kind'],r['impl'])==(k,i) and r['regime']==regime],key=lambda r:r['seed']) for k,i in methods}
    res={}
    for key,rr in data.items():
        res['/'.join(key)]={m:st.mean(r[m] for r in rr) for m in ['coverage','unique','valid','train_cpu_s','steps','inference_cpu_s','budget_coverage','budget_unique','budget_attempts','budget_s','budget_elapsed_s']}
    comparisons={}
    for other in methods:
        if other==('phase','cached'): continue
        d=[a['budget_coverage']-b['budget_coverage'] for a,b in zip(data['phase','cached'],data[other])]; n=len(d); mu=st.mean(d); se=st.stdev(d)/math.sqrt(n)
        comparisons['/'.join(other)]={'mean_diff':mu,'ci95':[mu-2.262157*se,mu+2.262157*se],'wins':sum(x>0 for x in d),'n':n}
    summary[regime]={'means':res,'paired_budget_coverage_differences_fpn03_minus_other':comparisons}
prev={(r['seed'],r['kind']):r for r in old['rows'] if r['regime']=='fixed_steps' and r['lam']==.25}
checks=[(r,k) for r in rows if r['regime']=='fixed_steps' and r['impl']=='legacy' for k in ['coverage','unique','valid','scale'] if r['kind']!='uniform']
summary['previous_v02_fixed_step_reproduction']={'checks':len(checks),'exact':sum(r[k]==prev[r['seed'],r['kind']][k] for r,k in checks)}
summary['equivalence']={k:{'tests':len(q),'max_logit_error':max(r['max_logit_error'] for r in q),'mean_logit_error':st.mean(r['mean_logit_error'] for r in q),'all_close':all(r['close'] for r in q),'sampled_answer_comparisons':len(q)*256*32,'sampled_differences':sum(r['sampled_differences'] for r in q),'threshold_differences':sum(r['threshold_differences'] for r in q)} for k in ['phase','latent'] for q in [[r for r in v['equivalence'] if r['kind']==k]]}
# Additional exact non-neural solver, no precomputed validity mask used by solver.
torch.set_num_threads(1); torch.set_num_interop_threads(1)
x,m=e.dataset()[2]; ts=[]
for i in range(110):
    start=time.process_time_ns(); w=(x[:,:8]*5).round().int(); t=(x[:,8]*40).round().int(); found=(w@e.BITS.T.int()==t[:,None]); dt=(time.process_time_ns()-start)/1e9
    if i>=10: ts.append(dt)
summary['exact_enumeration']={'all_correct':bool(torch.equal(found,m)),'coverage':float((found&m).sum()/m.sum()),'median_cpu_s':st.median(ts),'repeats':100,'total_solutions':int(found.sum())}
summary['memory']=v['memory']; (p/'fpn_v03_summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
