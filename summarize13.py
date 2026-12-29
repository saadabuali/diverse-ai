import glob,pandas as pd,numpy as np
from scipy.stats import t
for stage in ('screen','val'):
    x=pd.concat([pd.read_csv(p) for p in sorted(glob.glob(stage+'_*.csv'))],ignore_index=True)
    assert not x.duplicated(['task','seed','model','decoder']).any()
    assert len(x)==(288 if stage=='screen' else 840),(stage,len(x))
    x.to_csv(stage+'_results.csv',index=False)
    metrics=['params','deploy_bytes','train_steps','train_ms','fixed_cov','fixed_ms','all_cov','all_ms','b4_cov','b4_ms','b4_attempts','b8_cov','b8_ms','b8_attempts','peak_tensor_bytes']
    x.groupby(['model','decoder'])[metrics].mean().to_csv(stage+'_means.csv')
    x.groupby(['model','decoder','task'])[metrics].mean().to_csv(stage+'_by_task.csv')
    if stage=='val':
        s=x[x.decoder=='stream'].groupby(['seed','model']).mean(numeric_only=True)
        pairs=[]
        for a,b,ma,mb in [('shallow_fast','shallow_dense_fast','b4_cov','b4_cov'),('shallow_fast','compact_dense_fast','b4_cov','b4_cov'),('shallow_fast','compact_orthinit','b4_cov','b4_cov'),('shallow_fast','dense_fast','b4_cov','b8_cov'),('shallow_fast','dense_matched','b4_cov','b8_cov'),('shallow_fast','fused_orthinit','b4_cov','b8_cov'),('shallow_fast','shallow_dense_fast','all_cov','all_cov'),('shallow_fast','compact_dense_fast','all_cov','all_cov')]:
            d=s.xs(a,level='model')[ma]-s.xs(b,level='model')[mb];m=d.mean();h=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d));pairs.append(dict(candidate=a,control=b,candidate_metric=ma,control_metric=mb,mean=m,lo=m-h,hi=m+h,wins=int((d>0).sum()),n=len(d)))
        pd.DataFrame(pairs).to_csv('paired.csv',index=False)
        print(pd.DataFrame(pairs).round(3).to_string(index=False))
        print(x.groupby(['model','decoder'])[metrics].mean().round(3).to_string())
        print('fixed/all blockgray vs stream coverage max abs', (x.pivot(index=['task','seed','model'],columns='decoder',values='fixed_cov').eval('blockgray-stream')).abs().max(),(x.pivot(index=['task','seed','model'],columns='decoder',values='all_cov').eval('blockgray-stream')).abs().max())
