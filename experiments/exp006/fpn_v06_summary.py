import json, numpy as np
from scipy.stats import t
from pathlib import Path
j=json.loads(Path('fpn_v06_results.json').read_text()); rows=j['rows']; workers=j['workers']; methods=sorted({r['method'] for r in rows}); result={}; comparisons={}
for d in j['config']['dims']:
 result[d]={};comparisons[d]={}
 for m in methods:
  r=[a for a in rows if a['d']==d and a['method']==m]; w=[a for a in workers if a['d']==d and a['method']==m]
  if len(r)!=160 or len(w)!=10:continue
  avg=lambda key:float(np.mean([a[key] for a in r])); mw=lambda key:float(np.mean([a[key] for a in w])); s=dict(total=sum(a['unique'] for a in r),truth=sum(a['truth'] for a in r),unique=avg('unique'),coverage=float(np.mean([a['unique']/a['truth'] for a in r])),solved=sum(a['unique']>0 for a in r),complete=sum(a['complete'] for a in r),cpu_ms=avg('cpu_ms'),max_ms=max(a['cpu_ms'] for a in r),overruns=sum(a['cpu_ms']>10 for a in r),first_ms_median=float(np.median([a['first_ms'] for a in r if a['first_ms'] is not None])) if any(a['first_ms'] is not None for a in r) else None,branches=avg('branches'),nodes=avg('nodes'),rounds=avg('rounds'),updates=avg('updates'),phase_move=avg('phase_move'),abs_final_mu=float(np.mean([abs(a['final_mu']) for a in r])),params=w[0]['params'],steps=mw('steps'),train_ms=mw('train_s')*1000,tune_ms=mw('tune_s')*1000,peak_rss_mib=mw('peak_rss')/2**20,peak_increment_mib=float(np.mean([a['peak_rss']-a['start_rss'] for a in w]))/2**20,verified=sum(a['verified'] for a in r),zero_scales=sum(a['scale']==0 for a in w));result[d][m]=s
  print(d,m,{k:round(s[k],4) if isinstance(s[k],float) else s[k] for k in ['total','truth','unique','coverage','complete','cpu_ms','max_ms','first_ms_median','rounds','updates','abs_final_mu','steps','peak_increment_mib']})
 if 'adaptive' not in result[d]:continue
 for m in result[d]:
  if m=='adaptive':continue
  diffs=np.array([np.mean([a['unique'] for a in rows if a['d']==d and a['seed']==s and a['method']=='adaptive'])-np.mean([a['unique'] for a in rows if a['d']==d and a['seed']==s and a['method']==m]) for s in range(10)]); avg=float(diffs.mean()); delta=float(t.ppf(.975,9)*diffs.std(ddof=1)/np.sqrt(10));comparisons[d][m]=dict(mean_difference=avg,ci95=[avg-delta,avg+delta],wins=int((diffs>0).sum()),ties=int((diffs==0).sum()),losses=int((diffs<0).sum()))
 print('COMP',d,comparisons[d])
Path('fpn_v06_summary.json').write_text(json.dumps(dict(metrics=result,paired_comparisons=comparisons,config=j['config'],datasets=j['datasets'],errors=j['errors'],evaluations=len(rows),training_runs=len(j['trains'])),indent=2))
print('errors',len(j['errors']),'rows',len(rows),'training runs',len(j['trains']))
