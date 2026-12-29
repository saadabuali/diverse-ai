import pandas as pd,numpy as np,glob
from scipy.stats import t
x=pd.concat([pd.read_csv(f) for f in sorted(glob.glob('val_*.csv'))],ignore_index=True);assert len(x)==360 and not x.duplicated(['task','seed','model']).any();assert x[x.model!='lookup'].groupby(['task','model']).size().eq(10).all();x.to_csv('validation.csv',index=False)
cols=['params','weight_bytes','student_ms','student_steps','optimizer_state_bytes','teacher_ms','target_ms','total_train_ms','teacher_weight_bytes','teacher_optimizer_bytes','cache_bytes','f32_cov','f256_cov','f256_unique','f256_accuracy','f256_ms','b4_cov','b4_ms','b4_attempts','b8_cov','b8_ms','peak_inference_tensor_bytes']
m=x.groupby('model')[cols].mean();m.to_csv('means.csv');x.groupby(['task','model'])[cols].mean().to_csv('means_by_task.csv');print(m.round(3).to_string());print('\nCOVERAGE BY TASK\n',x.pivot_table(index='model',columns='task',values='f256_cov').round(3).to_string())
rows=[];a=x[x.model!='lookup'].groupby(['seed','model'])[['f32_cov','f256_cov','b4_cov','b8_cov']].mean();
for base in ['direct','marginal','sampled','direct_total','teacher','full_total']:
 for metric in a.columns:
  d=a.xs('mode50',level='model')[metric]-a.xs(base,level='model')[metric];delta=d.mean();h=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d));rows.append(dict(baseline=base,metric=metric,difference=delta,low=delta-h,high=delta+h,wins=int((d>0).sum()),seeds=len(d)))
r=pd.DataFrame(rows);r.to_csv('paired.csv',index=False);print('\nPAIRED\n',r.round(3).to_string(index=False))
