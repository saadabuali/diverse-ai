import json, statistics, math
from pathlib import Path
import numpy as np
j=json.loads(Path('fpn_v04_results.json').read_text()); rows=j['rows']; workers=j['workers']; methods=['plain','noise','latent','phase','uniform','mitm','branch_bound']; out={}
assert len(rows)==3360 and len(workers)==210 and not j['errors']
assert all(r['unique']<=r['truth'] and (not r['complete'] or r['unique']==r['truth']) for r in rows)
assert all(w['end_vms']<=w['cap_bytes'] for w in workers)
for d in [16,24,32]:
 out[d]={}
 for m in methods:
  rr=[r for r in rows if r['d']==d and r['method']==m]; ww=[w for w in workers if w['d']==d and w['method']==m]; mean=lambda s:float(np.mean(s)); out[d][m]=dict(total=sum(r['unique'] for r in rr),unique=mean([r['unique'] for r in rr]),coverage=mean([r['unique']/r['truth'] for r in rr]),solved=sum(r['unique']>0 for r in rr),full=sum(r['unique']==r['truth'] for r in rr),cpu_ms=mean([r['cpu_ms'] for r in rr]),max_cpu_ms=max(r['cpu_ms'] for r in rr),attempts=mean([r['attempts'] for r in rr]),params=ww[0]['params'],train_ms=1000*mean([w['train_s'] for w in ww]),tune_ms=1000*mean([w['tune_s'] for w in ww]),steps=mean([w['steps'] for w in ww]),peak_rss_mib=mean([w['peak_rss']/2**20 for w in ww]),max_rss_mib=max(w['peak_rss']/2**20 for w in ww),rss_growth_mib=mean([(w['peak_rss']-w['start_rss'])/2**20 for w in ww]),zero_scale=sum(w['scale']==0 for w in ww))
 for m in ['plain','noise','latent','uniform','mitm','branch_bound']:
  diff=[]
  for s in range(10):
   get=lambda k:mean([r['unique'] for r in rows if r['d']==d and r['seed']==s and r['method']==k]);diff.append(get('phase')-get(m))
  a=mean(diff); h=2.262157*statistics.stdev(diff)/math.sqrt(10);out[d]['phase_vs_'+m]=dict(mean=a,ci=[a-h,a+h],wins=sum(v>0 for v in diff),ties=sum(v==0 for v in diff))
Path('fpn_v04_summary.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
