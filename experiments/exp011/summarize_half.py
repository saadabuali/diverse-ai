import pandas as pd,numpy as np
from pathlib import Path
from scipy.stats import t
p=Path(__file__).parent
x=pd.concat([pd.read_csv(f) for f in p.glob('half_*.csv') if f.stem in ('half_factorial','half_entangled','half_interaction')],ignore_index=True);assert len(x)==60 and not x.duplicated(['task','seed','model']).any();x.to_csv(p/'half_budget_results.csv',index=False)
print(x.groupby(['model','task']).budget4_coverage.mean().unstack().round(3));print(x.groupby('model')[['budget4_coverage','train_ms','budget4_cpu_ms','budget4_attempts','deploy_bytes']].mean().round(3).to_string());y=pd.read_csv(p/'validation_results.csv');z=x.groupby(['seed','model']).budget4_coverage.mean().unstack();w=y.groupby(['seed','model']).budget8_coverage.mean().unstack()
for n,v in [('compact_dense_half',z.compact_dense),('direct_full',w.direct),('dense_matched_full',w.dense_matched)]:
    d=z.compact7-v;m=d.mean();ci=t.ppf(.975,9)*d.std(ddof=1)/np.sqrt(10);print(n,m,m-ci,m+ci,int((d>0).sum()))
print('max train',x.train_ms.max(),'max avg inference',x.budget4_cpu_ms.max())
