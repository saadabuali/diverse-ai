import json, numpy as np
from scipy.stats import t
from pathlib import Path
j=json.loads(Path('fpn_v05_results.json').read_text()); rows=j['rows']; workers=j['workers']; methods=['fixed','noise','phase','phase_off','analytic','random_order','branch_bound','mitm']; result={}
assert not j['errors'] and len(rows)==3840 and len(workers)==240
for d in [16,24,32]:
 result[d]={}
 for m in methods:
  r=[a for a in rows if a['d']==d and a['method']==m]; w=[a for a in workers if a['d']==d and a['method']==m]; assert len(r)==160 and len(w)==10
  mean=lambda key:float(np.mean([a[key] for a in r])); mw=lambda key:float(np.mean([a[key] for a in w])); s=dict(total=sum(a['unique'] for a in r),truth=sum(a['truth'] for a in r),unique=mean('unique'),coverage=float(np.mean([a['unique']/a['truth'] for a in r])),solved=sum(a['unique']>0 for a in r),complete=sum(a['complete'] for a in r),cpu_ms=mean('cpu_ms'),max_ms=max(a['cpu_ms'] for a in r),overruns=sum(a['cpu_ms']>10 for a in r),first_ms_median=float(np.median([a['first_ms'] for a in r if a['first_ms'] is not None])) if any(a['first_ms'] is not None for a in r) else None,branches=mean('branches'),nodes=mean('nodes'),params=w[0]['params'],steps=mw('steps'),train_ms=mw('train_s')*1000,tune_ms=mw('tune_s')*1000,peak_rss_mib=mw('peak_rss')/2**20,peak_increment_mib=float(np.mean([a['peak_rss']-a['start_rss'] for a in w]))/2**20,zero_scales=sum(a['scale']==0 for a in w),verified=sum(a['verified'] for a in r)); result[d][m]=s
  print(d,m,{k:round(s[k],4) if isinstance(s[k],float) else s[k] for k in ['total','truth','unique','coverage','solved','complete','cpu_ms','max_ms','first_ms_median','nodes','params','steps','train_ms','tune_ms','peak_rss_mib','zero_scales']})
 print('---')
comp={}
for d in [16,24,32]:
 comp[d]={}
 for m in methods:
  if m=='phase':continue
  diffs=np.array([np.mean([a['unique'] for a in rows if a['d']==d and a['seed']==s and a['method']=='phase'])-np.mean([a['unique'] for a in rows if a['d']==d and a['seed']==s and a['method']==m]) for s in range(10)]); avg=float(diffs.mean()); se=float(diffs.std(ddof=1)/np.sqrt(10)); delta=float(t.ppf(.975,9)*se); comp[d][m]={'mean_difference':avg,'ci95':[avg-delta,avg+delta],'wins':int((diffs>0).sum()),'ties':int((diffs==0).sum()),'losses':int((diffs<0).sum())}
 print('COMP',d,comp[d])
print('maximum overrun',max(r['cpu_ms'] for r in rows)); print('train max',max(w['train_s'] for w in workers)); print('cap',j['datasets']); print('verified',sum(a['verified'] for a in rows));print('tuned validation phase:',[(d,np.mean([max(a[0] for a in w['tune_scores'])-w['tune_scores'][0][0] for w in workers if w['d']==d and w['method']=='phase'])) for d in [16,24,32]])
Path('fpn_v05_summary.json').write_text(json.dumps({'metrics':result,'paired_comparisons':comp,'datasets':j['datasets'],'config':j['config']},indent=2))
