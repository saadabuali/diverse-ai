"""Post-hoc active perturbation check. Run beside floating_phase_experiment.py."""
import json, statistics, math, sys
from pathlib import Path
import torch
import floating_phase_experiment as e

def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    train, val, test=e.dataset(); rows=[]; memory={}
    for seed in range(10):
        kinds=['noise','phase'] if seed%2==0 else ['phase','noise']
        for kind in kinds:
            model,_=e.train(kind,seed,train,200)
            for scale in [.5,1.]:
                x,m=test
                r=e.measure(e.proposals(model,x,scale,e.ATTEMPTS,seed+40000),m)
                r.update(kind=kind,scale=scale,seed=seed,inference_cpu_s=e.timing(model,test,scale,seed+50000))
                rows.append(r)
                if seed==0 and scale==.5: memory[kind]=e.tensor_memory(model,test,scale,seed+40000)
    out={'rows':rows,'active_memory':memory}
    Path(__file__).with_name('floating_phase_diagnostics.json').write_text(json.dumps(out,indent=2))
    for scale in [.5,1.]:
        for kind in ['noise','phase']:
            rr=[r for r in rows if r['kind']==kind and r['scale']==scale]
            print(scale,kind,{k:statistics.mean(r[k] for r in rr) for k in ['coverage','valid','unique','inference_cpu_s']})
    print(memory)
if __name__=='__main__': main()
