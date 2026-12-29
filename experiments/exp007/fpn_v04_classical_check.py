"""Post-hoc optimized exact solver diagnostic on the same 32-variable test set."""
import fpn_v04_experiment as e
import numpy as np, torch, json, resource, time
from pathlib import Path

def optimized(w,t):
 n=len(w)//2;a=e.sums(w[:n]);b=e.sums(w[n:]);L=np.argsort(a,kind='stable')[::-1];R=np.argsort(b,kind='stable');b=b[R];need=t-a[L];lo=np.searchsorted(b,need,'left'); match=(lo<len(b))&(b[np.minimum(lo,len(b)-1)]==need);left=L[match];lo=lo[match];hi=np.searchsorted(b,need[match],'right');return np.array([int(l+(R[j]<<n)) for l,x,y in zip(left,lo,hi) for j in range(x,y)],dtype=np.int64)

def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);raw,_,_,counts,_,_=e.dataset(32);j=json.loads(Path('fpn_v04_results.json').read_text());cap=j['datasets'][2]['cap_bytes']; resource.setrlimit(resource.RLIMIT_AS,(cap,cap)); before=e.status();rows=[]
 for i in range(e.NT+e.NV,len(raw)):
  w,t=raw[i,:-1],raw[i,-1];start=time.process_time_ns();ids=optimized(w,t);good=e.verify(ids,w,t);n=len(set(map(int,good)));ms=(time.process_time_ns()-start)/1e6;assert n==counts[i]==len(ids);rows.append(dict(problem=i,truth=int(counts[i]),elapsed_ms=ms,unique_10ms=n if ms<=10 else 0,unique_50ms=n if ms<=50 else 0))
 after=e.status();payload=dict(cap=cap,before=before,after=after,rows=rows);Path('fpn_v04_classical_check.json').write_text(json.dumps(payload,indent=2)); print('complete',sum(r['unique_10ms']>0 for r in rows),sum(r['unique_50ms']>0 for r in rows),'unique',sum(r['unique_10ms'] for r in rows),sum(r['unique_50ms'] for r in rows),'mean ms',np.mean([r['elapsed_ms'] for r in rows]),'max',max(r['elapsed_ms'] for r in rows),'memory',after)
if __name__=='__main__':main()
