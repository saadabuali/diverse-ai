import pandas as pd, numpy as np,json
from scipy.stats import t
from pathlib import Path
p=Path(__file__).resolve().parent
d=pd.concat([pd.read_csv(p/(task+'.csv')) for task in ('factorial','entangled')],ignore_index=True)
assert len(d)==560,len(d)
assert not d.duplicated(['task','seed','regime','model']).any()
assert (d.params==2832).all()
assert (d.groupby(['task','regime','model']).size()==10).all()
d.to_csv(p/'scn_v10_results.csv',index=False)
metrics=['budget8_coverage','budget2_coverage','fixed_coverage','fixed_accuracy','det_coverage','test_nll','train_steps','train_ms','cache_ms','fixed_cpu_ms','peak_tensor_bytes','budget8_attempts','budget8_cpu_ms']
g=d.groupby(['task','regime','model'])[metrics].mean().reset_index()
g.to_csv(p/'means.csv',index=False)
comparisons=[]
for (task,regime),s in d.groupby(['task','regime']):
 for a,b in [('progressive_r1','fixed7_r1'),('progressive_r3','fixed7_r3'),('progressive_r7','fixed7_r7'),('progressive_r1','fixed1'),('progressive_r3','scn_expanded'),('progressive_r7','elastic_adaptive'),('progressive_r7','scn_expanded'),('progressive_r7','direct'),('fixed7_r7','direct'),('fixed7_r7','scn_expanded'),('fixed7_r7','elastic_adaptive')]:
  for metric in ['budget8_coverage','fixed_coverage','budget2_coverage']:
   z=s.pivot(index='seed',columns='model',values=metric); delta=z[a]-z[b]; mean=delta.mean(); ci=t.ppf(.975,len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta)); comparisons.append(dict(task=task,regime=regime,a=a,b=b,metric=metric,difference=mean,ci_low=mean-ci,ci_high=mean+ci,wins=int((delta>0).sum()),ties=int((delta==0).sum())))
pd.DataFrame(comparisons).to_csv(p/'paired.csv',index=False)
print('rows',len(d),'training runs',len(d.assign(family=d.model.str.replace(r'_(r[137]|factored|expanded|adaptive|low|high)$','',regex=True)).drop_duplicates(['task','seed','regime','family'])))
for (task,regime),s in g.groupby(['task','regime']):
 print(task,regime); print(s.set_index('model')[metrics].round(3).to_string())
print('paired primary'); print(pd.DataFrame(comparisons).query("regime=='time' and metric=='budget8_coverage'").round(3).to_string(index=False))
