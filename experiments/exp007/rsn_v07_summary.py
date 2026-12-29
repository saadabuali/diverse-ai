import json,csv,math
from pathlib import Path
import numpy as np
from scipy.stats import t
p=Path('rsn_v07_results.json');x=json.loads(p.read_text()); rows=x['rows']; workers=x['workers']; out={'config':x['config'],'datasets':x['datasets'],'errors':x['errors'],'n_records':len(rows),'n_training':len(x['trains']),'dimensions':{}}
for d in sorted(set(r['d'] for r in rows)):
 methods={};pairs={};ds=[r for r in rows if r['d']==d]; seeds=sorted(set(r['seed'] for r in ds));
 for m in sorted(set(r['method'] for r in ds)):
  rr=[r for r in ds if r['method']==m];ww=[r for r in workers if r['d']==d and r['method']==m]
  methods[m]=dict(n=len(rr),unique=sum(r['unique'] for r in rr),avg_unique=float(np.mean([r['unique'] for r in rr])),coverage=float(np.mean([r['unique']/r['truth'] for r in rr])),truth=sum(r['truth'] for r in rr),complete=sum(r['complete'] for r in rr),all_solutions=sum(r['unique']==r['truth'] for r in rr),cpu_ms=float(np.mean([r['cpu_ms'] for r in rr])),max_cpu_ms=max(r['cpu_ms'] for r in rr),first_ms=float(np.median([r['first_ms'] for r in rr if r['first_ms'] is not None])) if any(r['first_ms'] is not None for r in rr) else None,branches=sum(r['branches'] for r in rr),nodes=sum(r['nodes'] for r in rr),repeats=sum(r['repeated_branches'] for r in rr),duplicate_outputs=sum(r['duplicate_outputs'] for r in rr),updates=sum(r['updates'] for r in rr),params=ww[0]['params'],steps=float(np.mean([r['steps'] for r in ww])),train_ms=float(np.mean([r['train_s']*1000 for r in ww])),rss_mib=float(np.mean([(r['peak_rss']-r['start_rss'])/2**20 for r in ww])))
  if m!='rsn':
   diff=[np.mean([r['unique'] for r in ds if r['seed']==s and r['method']=='rsn'])-np.mean([r['unique'] for r in ds if r['seed']==s and r['method']==m]) for s in seeds];n=len(diff); avg=float(np.mean(diff));hw=float(t.ppf(.975,n-1)*np.std(diff,ddof=1)/math.sqrt(n)) if n>1 else None;pairs[m]=dict(diff=avg,ci=[avg-hw,avg+hw] if hw is not None else None,wins=sum(v>0 for v in diff),losses=sum(v<0 for v in diff),ties=sum(v==0 for v in diff))
 out['dimensions'][d]=dict(methods=methods,pairs=pairs)
Path('rsn_v07_summary.json').write_text(json.dumps(out,indent=2,default=lambda v:v.item()));print('n',out['n_records'],'trains',out['n_training'],'errors',len(out['errors']))
for d,r in out['dimensions'].items():
 print('\nDIM',d);print('method, unique, coverage, all, time, first, repeats, duplicate outputs, updates, rss, steps')
 for m,v in r['methods'].items():print(m,v['unique'],round(v['coverage']*100,3),v['all_solutions'],round(v['cpu_ms'],3),v['first_ms'],v['repeats'],v['duplicate_outputs'],v['updates'],round(v['rss_mib'],3),v['steps'])
 print('pairs',r['pairs'])
