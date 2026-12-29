import pandas as pd, numpy as np
from pathlib import Path
from scipy.stats import t
files=sorted(Path('.').glob('val_*.csv'));d=pd.concat([pd.read_csv(f) for f in files]);assert len(d)==400 and not d.duplicated(['task','seed','model']).any();assert d.groupby(['task','seed']).size().eq(10).all();d.to_csv('validation.csv',index=False)
cols=['params','deploy_bytes','optimizer_state_bytes','train_steps','train_ms','fixed32_cov','fixed256_cov','fixed32_ms','fixed256_ms','b4_cov','b8_cov','b4_ms','b8_ms','b4_attempts','b8_attempts','peak_inference_tensor_bytes','nll'];g=d.groupby('model')[cols].mean();g.to_csv('means.csv');d.groupby(['model','task'])[cols].mean().to_csv('means_by_task.csv')
rows=[]
for met in ['b4_cov','b8_cov','fixed256_cov','fixed32_cov']:
 p=d.groupby(['seed','model'])[met].mean().unstack()
 for m in p:
  for b in ['rms6','scn6','adam12','adafactor30','full_adam12','full_rms6']:
   if m==b:continue
   x=p[m]-p[b];delta=x.mean();ci=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));rows.append(dict(metric=met,model=m,baseline=b,difference=delta,low=delta-ci,high=delta+ci,wins=int((x>0).sum()),n=len(x)))
# Original target: compact at half inference budget vs full model at full budget.
p=d.groupby(['seed','model'])[['b4_cov','b8_cov']].mean()
for m in d.model.unique():
 if m.startswith('full'):continue
 for b in ['full_adam12','full_rms6']:
  x=p.xs(m,level='model').b4_cov-p.xs(b,level='model').b8_cov;delta=x.mean();ci=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));rows.append(dict(metric='half_vs_full',model=m,baseline=b,difference=delta,low=delta-ci,high=delta+ci,wins=int((x>0).sum()),n=len(x)))
pd.DataFrame(rows).to_csv('paired.csv',index=False)
print(g.round(3).to_string());print('paired versus rms6');print(pd.DataFrame(rows).query('baseline=="rms6" and metric in ["b4_cov","fixed256_cov"]').round(3).to_string(index=False));print('max train',d.train_ms.max(),'max b4',d.b4_ms.max(),'max b8',d.b8_ms.max())
