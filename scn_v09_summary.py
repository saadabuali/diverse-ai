"""Combine two independently executed task files and report paired statistics."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import t

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default='.'); ap.add_argument('--previous',default=None); a=ap.parse_args(); out=Path(a.out)
    parts=[out/x/'scn_v09_results.csv' for x in ('factorial','entangled')]
    d=pd.concat([pd.read_csv(p) for p in parts],ignore_index=True) if all(p.exists() for p in parts) else pd.read_csv(out/'scn_v09_results.csv')
    assert len(d)==280 and not d.duplicated(['task','seed','regime','model']).any()
    assert (d.params==2832).all() and (d.groupby(['task','regime','model']).size()==10).all()
    assert not d[['fixed_coverage','budget8_coverage','train_ms']].isna().any().any()
    d.to_csv(out/'scn_v09_results.csv',index=False)
    keys=['train_steps','train_ms','cache_ms','peak_tensor_bytes','test_nll','det_coverage','fixed_coverage','fixed_accuracy','fixed_cpu_ms','budget2_coverage','budget8_coverage','budget8_unique','budget8_attempts','budget8_cpu_ms','high_fraction','equivalence_error']
    summary={'rows':len(d),'training_runs':len(d[d.model.isin(['scn','direct','latent','elastic'])]),'groups':[],'paired':[]}
    for (task,regime,model),g in d.groupby(['task','regime','model']):
        summary['groups'].append(dict(task=task,regime=regime,model=model,**{k:float(g[k].mean()) if g[k].notna().any() else None for k in keys}))
    for (task,regime),g in d.groupby(['task','regime']):
        for metric in ['budget8_coverage','budget2_coverage','fixed_coverage','cache_ms','fixed_cpu_ms']:
            p=g.pivot(index='seed',columns='model',values=metric)
            for competitor in ['scn','direct','latent','elastic_low','elastic_high','elastic_dense']:
                z=p.elastic-p[competitor]; m=z.mean(); half=t.ppf(.975,len(z)-1)*z.std(ddof=1)/np.sqrt(len(z))
                summary['paired'].append(dict(task=task,regime=regime,metric=metric,competitor=competitor,diff=float(m),ci95=[float(m-half),float(m+half)],higher=int((z>0).sum()),lower=int((z<0).sum()),ties=int((z==0).sum())))
    e=d[d.model=='elastic']; summary['gate']={'min_high_fraction':float(e.high_fraction.min()),'max_high_fraction':float(e.high_fraction.max()),'all_high_models':int((e.high_fraction==1).sum()),'all_low_models':int((e.high_fraction==0).sum()),'models':len(e),'max_equivalence_error':float(e.equivalence_error.max())}
    summary['max_train_ms_time']=float(d[d.regime=='time'].train_ms.max()); summary['max_mean_inference_ms_8']=float(d.budget8_cpu_ms.max())
    if a.previous:
        prev=pd.read_csv(a.previous); match=d[(d.regime=='steps')&d.model.isin(['scn','direct','latent'])].merge(prev[prev.regime=='steps'],on=['task','regime','model','seed'],suffixes=('_new','_old'))
        summary['previous_fixed_step_check']={k:{'count':len(match),'max_abs_difference':float((match[k+'_new']-match[k+'_old']).abs().max())} for k in ['fixed_coverage','fixed_accuracy','det_coverage','test_nll']}
    (out/'scn_v09_summary.json').write_text(json.dumps(summary,indent=2))
    print(d.groupby(['task','regime','model'])[keys].mean().round(4).to_string()); print(json.dumps(summary['gate'],indent=2)); print(summary.get('previous_fixed_step_check'))
if __name__=='__main__': main()
