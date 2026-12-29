"""Summarize paired results from experiment 002 (10-seed Student-t intervals)."""
import json, statistics as s, math
from pathlib import Path
root=Path(__file__).parent
p=json.loads((root/'fpn_v02_results.json').read_text()); rows=p['rows']
old=json.loads((root/'floating_phase_results.json').read_text())['rows']
metrics=['coverage','unique','valid','solved','threshold_coverage','zero_scale_coverage','conditional_entropy','entropy_gap','active_entropy_gap','train_cpu_s','steps','inference_cpu_s','budget_coverage','budget_unique','budget_valid','budget_attempts','scale','train_budget_s','budget_s']
def group(reg,kind,lam): return sorted([r for r in rows if r['regime']==reg and r['kind']==kind and r['lam']==lam],key=lambda r:r['seed'])
def diff(a,b,metric):
    assert len(a)==len(b)==10 and [r['seed'] for r in a]==[r['seed'] for r in b]
    d=[x[metric]-y[metric] for x,y in zip(a,b)]; mean=s.mean(d); half=2.262157*s.stdev(d)/math.sqrt(10)
    return {'mean':mean,'95_ci':[mean-half,mean+half],'wins':sum(x>0 for x in d),'ties':sum(x==0 for x in d)}
summary={}
for reg in ['fixed_steps','matched_train_cpu']:
    print('\n'+reg); summary[reg]={'means':{},'contrasts':{}}
    for kind in ['plain','noise','phase','latent']:
        for lam in [0.,.25]:
            r=group(reg,kind,lam); assert len(r)==10
            means={m:s.mean(x[m] for x in r) for m in metrics}; means['zero_scale_seeds']=sum(x['scale']==0 for x in r)
            summary[reg]['means'][f'{kind}/{lam}']=means
            print(kind,lam, ' '.join(f'{m}={means[m]:.6g}' for m in metrics), 'scale0=',means['zero_scale_seeds'])
    for name,a,b in [('phase_v02_minus_v01',('phase',.25),('phase',0.)),('phase_v02_minus_noise_v02',('phase',.25),('noise',.25)),('phase_v02_minus_noise_v01',('phase',.25),('noise',0.)),('phase_v02_minus_latent_v02',('phase',.25),('latent',.25))]:
        d={m:diff(group(reg,*a),group(reg,*b),m) for m in ['coverage','budget_coverage','threshold_coverage','unique','budget_unique','valid']}; summary[reg]['contrasts'][name]=d
        print(name,d)
    # Difference in differences: did the new loss help the phase net more?
    a,b,c,d=[group(reg,*k) for k in [('phase',.25),('phase',0.),('noise',.25),('noise',0.)]]
    dd=[(x['coverage']-y['coverage'])-(z['coverage']-w['coverage']) for x,y,z,w in zip(a,b,c,d)]
    h=2.262157*s.stdev(dd)/math.sqrt(10); summary[reg]['interaction_coverage']={'mean':s.mean(dd),'95_ci':[s.mean(dd)-h,s.mean(dd)+h]}; print('interaction',summary[reg]['interaction_coverage'])
# Confirm deterministic V0.1 replication against the saved Experiment 001 rows.
look={(r['kind'],r['seed']):r for r in old}; compare=['coverage','unique','valid','solved','scale','threshold_coverage','zero_scale_coverage']
rep=[(r['kind'],r['seed'],m) for r in rows if r['regime']=='fixed_steps' and r['lam']==0 for m in compare if r[m]!=look[(r['kind'],r['seed'])][m]]
summary['v01_replication_mismatches']=rep; summary['memory']=p['memory']; print('V0.1 replication mismatches:',rep); print('memory',p['memory'])
(root/'fpn_v02_summary.json').write_text(json.dumps(summary,indent=2))
