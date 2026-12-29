import pandas as pd,numpy as np,glob,os,json
from scipy.stats import t

def load(pattern,expected):
    files=sorted(f for f in glob.glob(pattern) if f.endswith(('_factorial.csv','_entangled.csv','_interaction.csv','_routes.csv')));d=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    assert len(d)==expected,(pattern,len(d),expected)
    assert not d.duplicated(['task','seed','model','decoder']).any()
    return d

def pair(data,a,b,metric='b8_cov',da='stream',db='stream',task=None):
    if task is not None:data=data[data.task==task]
    aa=data[(data.model==a)&(data.decoder==da)].groupby('seed')[metric].mean();bb=data[(data.model==b)&(data.decoder==db)].groupby('seed')[metric].mean();d=aa-bb;assert len(d)==10 and not d.isna().any();ci=t.ppf(.975,9)*d.std(ddof=1)/np.sqrt(10)
    return dict(task=task or 'overall',a=a,decoder_a=da,b=b,decoder_b=db,metric=metric,a_mean=aa.mean(),b_mean=bb.mean(),delta=d.mean(),lo=d.mean()-ci,hi=d.mean()+ci,wins=int((d>0).sum()),n=10)

s=load('screen_*.csv',324);s2=load('screen2_*.csv',192);v=load('val_*.csv',1440)
s.to_csv('screen_results.csv',index=False);s2.to_csv('screen2_results.csv',index=False);v.to_csv('validation_results.csv',index=False)
metrics=['params','deploy_bytes','train_ms','train_steps','fixed_cov','fixed_unique','fixed_accuracy','fixed_ms','b4_cov','b4_ms','b4_attempts','b8_cov','b8_unique','b8_accuracy','b8_ms','b8_attempts','peak_tensor_bytes','legacy_peak_tensor_bytes']
mean=v.groupby(['model','decoder'])[metrics].mean();by=v.groupby(['task','model','decoder'])[metrics].mean()
mean.to_csv('means_overall.csv');by.to_csv('means_by_task.csv')
ps=[]
for task in [None,'factorial','entangled','interaction','routes']:
    for a,b in [('fused_orthinit','dense_same'),('fused_orthinit','dense_matched'),('fused_orthinit','fused7'),('fused_orthinit','orth_reg'),('compact_orthinit','compact_dense'),('compact_orthinit','compact7'),('fused7','learned7')]:
        for metric in ['b8_cov','b4_cov','fixed_cov','train_steps','fixed_ms']:
            ps.append(pair(v,a,b,metric,task=task))
    for a in ['fused_orthinit','dense_same','compact_orthinit','compact_dense']:
        for b in ['iid','stratified','structured']:
            for metric in ['b8_cov','b4_cov','fixed_cov','fixed_ms']:
                ps.append(pair(v,a,a,metric,'stream',b,task))
    # Compare reduced inference budget to ordinary full budget separately.
    for a in ['fused_orthinit','compact_orthinit']:
        aa=v[(v.model==a)&(v.decoder=='stream')].copy();aa['b8_cov']=aa['b4_cov'];bb=v[(v.model=='dense_same')&(v.decoder=='stream')];tmp=pd.concat([aa,bb]);r=pair(tmp,a,'dense_same',task=task);r['metric']='b4_vs_b8_cov';ps.append(r)
pd.DataFrame(ps).to_csv('paired.csv',index=False)
classical=[]
for line in open('val_routes.log'):
    if line.startswith('CLASSICAL '):
        _,seed,js=line.split(' ',2)
        for r in json.loads(js):classical.append(dict(seed=int(seed),**r))
assert len(classical)==50
pd.DataFrame(classical).to_csv('classical_routes.csv',index=False)
print('PRIMARY: stream')
print(mean.xs('stream',level='decoder').round(3).to_string())
print('\nPER TASK COVERAGE')
print(by.xs('stream',level='decoder').b8_cov.unstack('task').round(2).to_string())
print('\nDECODERS')
print(mean.loc[['fused_orthinit','dense_same','compact_orthinit','compact_dense'],['b8_cov','b4_cov','fixed_cov','fixed_ms','b8_ms','b8_attempts','peak_tensor_bytes','legacy_peak_tensor_bytes']].round(3).to_string())
print('\nPAIRED OVERALL STREAM b8_cov')
pdps=pd.DataFrame(ps);print(pdps[(pdps.task=='overall')&(pdps.metric=='b8_cov')].round(3).to_string(index=False))
print('\nCLASSICAL',pd.DataFrame(classical).mean().to_dict())
