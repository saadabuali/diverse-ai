import pandas as pd,glob,numpy as np
from scipy.stats import t
h=pd.concat(map(pd.read_csv,['half_'+k+'.csv' for k in ('factorial','entangled','interaction','routes')]),ignore_index=True)
# Only per-task files when rerunning after aggregate has been written.
h=h.drop_duplicates(['task','seed','model','decoder']);assert len(h)==80
h.to_csv('half_budget_results.csv',index=False)
v=pd.read_csv('validation_results.csv');rows=[]
for task in [None,'factorial','entangled','interaction','routes']:
    hh=h if task is None else h[h.task==task];vv=v if task is None else v[v.task==task]
    a=hh[hh.model=='compact_orthinit'].groupby('seed').b4_cov.mean()
    for label,b in [('compact_dense_half',hh[hh.model=='compact_dense'].groupby('seed').b4_cov.mean()),('dense_matched_full',vv[(vv.model=='dense_matched')&(vv.decoder=='stream')].groupby('seed').b8_cov.mean())]:
        d=a-b;ci=t.ppf(.975,9)*d.std(ddof=1)/np.sqrt(10);rows.append(dict(task=task or 'overall',a='compact_orthinit_half',b=label,a_mean=a.mean(),b_mean=b.mean(),delta=d.mean(),lo=d.mean()-ci,hi=d.mean()+ci,wins=int((d>0).sum())))
pd.DataFrame(rows).to_csv('half_paired.csv',index=False)
print(h.groupby('model')[['train_ms','train_steps','fixed_cov','fixed_ms','b4_cov','b4_ms','b8_cov','b8_ms']].mean().to_string())
print(pd.DataFrame(rows).to_string(index=False))
