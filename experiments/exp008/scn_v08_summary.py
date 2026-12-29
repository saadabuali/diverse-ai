"""Summarize the raw CSV using paired, seed-level t intervals."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
p=Path(__file__).resolve().parent
x=pd.read_csv(p/'scn_v08_results.csv'); assert len(x)==120
assert (x.groupby(['task','regime','model']).size()==10).all()
assert (x.params==2832).all()
summary={'n_runs':len(x),'groups':[], 'paired':[]}
for (task,regime,model),g in x.groupby(['task','regime','model']):
    summary['groups'].append(dict(task=task,regime=regime,model=model,**{k:float(g[k].mean()) for k in g.select_dtypes('number').columns if k!='seed' and g[k].notna().any()}))
for (task,regime),g in x.groupby(['task','regime']):
    for metric in ('fixed_coverage','budget2_coverage','budget8_coverage','det_coverage'):
        v=g.pivot(index='seed',columns='model',values=metric)
        for baseline in ('latent','direct'):
            d=v.scn-v[baseline]; m=float(d.mean()); h=float(t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)))
            summary['paired'].append(dict(task=task,regime=regime,metric=metric,baseline=baseline,mean_difference=m,ci95=[m-h,m+h],wins=int((d>0).sum()),n=len(d)))
a=x[x.model=='scn']; summary['equivalence']={'max_abs_logit_error':float(a.eq_logit_max.max()),'identical_coverage_runs':int((a.expanded_coverage==a.fixed_coverage).sum()),'identical_accuracy_runs':int((a.expanded_accuracy==a.fixed_accuracy).sum()),'n':len(a)}
summary['max_measured_train_ms_time_regime']=float(x[x.regime=='time'].train_ms.max()); summary['max_mean_inference_ms_by_row_budget8']=float(x.budget8_cpu_ms.max())
(p/'scn_v08_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
print(json.dumps(summary['equivalence'],indent=2)); print('max training ms',summary['max_measured_train_ms_time_regime']); print('max row mean 8ms inference',summary['max_mean_inference_ms_by_row_budget8'])
