import pandas as pd,numpy as np
from scipy.stats import t
from pathlib import Path
p=Path(__file__).parent
files=sorted(p.glob('val_*.csv'));x=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
assert len(x)==270 and not x.duplicated(['task','seed','model']).any()
assert set(x.seed)==set(range(100,110));assert (x.groupby(['task','model']).size()==10).all()
assert (x.logit_error<1e-4).all()
x.to_csv(p/'validation_results.csv',index=False)
metrics=['budget8_coverage','budget2_coverage','fixed_coverage','fixed_accuracy','det_coverage','params','deploy_bytes','train_ms','train_steps','fixed_cpu_ms','cache_ms','peak_tensor_bytes','budget8_attempts','budget8_cpu_ms','logit_error']
means=x.groupby(['task','model'])[metrics].mean(); overall=x.groupby('model')[metrics].mean();means.to_csv(p/'means_by_task.csv');overall.to_csv(p/'means_overall.csv')
rows=[]
for task in ['factorial','entangled','interaction','overall']:
    z=x if task=='overall' else x[x.task==task]
    for metric in ['budget8_coverage','fixed_coverage','budget2_coverage']:
        table=z.groupby(['seed','model'])[metric].mean().unstack()
        for a,b in [('orth_reg','learned7'),('orth_reg','dense_matched'),('orth_reg','dense_same'),('orth_reg','orth_fixed'),('orth_reg','direct'),('learned7','dense_same'),('learned7','orth_fixed'),('learned7','dense_matched'),('compact7','compact_dense'),('compact7','dense_matched'),('compact7','direct'),('orth_reg','scn3')]:
            d=table[a]-table[b];m=d.mean();ci=t.ppf(.975,9)*d.std(ddof=1)/np.sqrt(10)
            rows.append(dict(task=task,metric=metric,candidate=a,baseline=b,difference=m,lower=m-ci,upper=m+ci,wins=int((d>0).sum()),ties=int((d==0).sum())))
r=pd.DataFrame(rows);r.to_csv(p/'paired.csv',index=False)
print('FULL RECORDS',len(x),'MAX LOGIT ERROR',x.logit_error.max(),'MAX TRAIN TIME',x.train_ms.max(),'MAX AVG INFERENCE TIME',x.budget8_cpu_ms.max())
for metric in ['budget8_coverage','fixed_coverage','budget2_coverage','fixed_accuracy']:
    print('\n',metric);print(means[metric].unstack(0).round(3).to_string())
print('\nOVERALL'); print(overall.round(3).to_string())
print('\nPAIRED 8MS');print(r[(r.metric=='budget8_coverage')].round(3).to_string(index=False))
