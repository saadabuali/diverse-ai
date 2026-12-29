import pandas as pd, numpy as np, glob
from scipy.stats import t
from pathlib import Path
for stage in ['screen','val']:
 fs=glob.glob(stage+'_*.csv')+(glob.glob('finish_*.csv') if stage=='screen' else [])
 d=pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(['task','seed','model','decoder'],keep='last')
 assert len(d)==(288 if stage=='screen' else 610),(stage,len(d))
 assert d.seed.nunique()==(3 if stage=='screen' else 10)
 assert not d.duplicated(['task','seed','model','decoder']).any()
 d.to_csv(stage+'_results.csv',index=False)
 cols=['params','deploy_bytes','optimizer_state_bytes','train_steps','train_ms','f32_cov','f256_cov','f256_unique','f256_accuracy','f32_ms','f256_ms','b4_cov','b4_ms','b4_attempts','b8_cov','b8_ms','peak_tensor_bytes']
 d.groupby(['model','decoder'])[cols].mean().to_csv(stage+'_means.csv')
 d.groupby(['task','model','decoder'])[cols+['contexts','references']].mean().to_csv(stage+'_by_task.csv')
 if stage=='val':
  models={'dense_rms':'bit','densewide_rms':'bit','dense_ada':'bit','scn':'bit','pair_input_rms':'joint','triple_static_rms':'joint','full_adam':'bit','full_rms':'bit'}
  dd=d[d.apply(lambda r: models.get(r.model)==r.decoder,axis=1)]
  rows=[]
  for a,b in [('pair_input_rms','densewide_rms'),('pair_input_rms','dense_rms'),('triple_static_rms','densewide_rms'),('triple_static_rms','dense_rms'),('pair_input_rms','triple_static_rms'),('densewide_rms','dense_rms'),('dense_ada','dense_rms')]:
   for task in ['all']+list(d.task.unique()):
    z=dd if task=='all' else dd[dd.task==task]
    for metric in ['f256_cov','b4_cov','b8_cov','f32_cov']:
     w=z.groupby(['seed','model'])[metric].mean().unstack();diff=w[a]-w[b];n=len(diff);half=t.ppf(.975,n-1)*diff.std(ddof=1)/n**.5
     rows.append(dict(a=a,b=b,task=task,metric=metric,difference=diff.mean(),lo=diff.mean()-half,hi=diff.mean()+half,wins=(diff>0).sum(),n=n))
  # Same grouped search baseline, exact same decoder implementation for pairs/triples
  for a,b,bd in [('pair_input_rms','dense_rms','pair'),('pair_input_rms','densewide_rms','pair'),('triple_static_rms','densewide_rms','triple')]:
   for metric in ['f256_cov','b4_cov','f32_cov']:
    aa=d[(d.model==a)&(d.decoder=='joint')].groupby('seed')[metric].mean();bb=d[(d.model==b)&(d.decoder==bd)].groupby('seed')[metric].mean();diff=aa-bb;n=len(diff);half=t.ppf(.975,n-1)*diff.std(ddof=1)/n**.5;rows.append(dict(a=a,b=b+'_'+bd,task='all',metric=metric,difference=diff.mean(),lo=diff.mean()-half,hi=diff.mean()+half,wins=(diff>0).sum(),n=n))
  pd.DataFrame(rows).to_csv('paired.csv',index=False)
print('complete')
