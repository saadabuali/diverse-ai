"""Controlled untrained gate fixture: verify executed row count, not learned quality."""
from scn_v09_experiment import Elastic,torch,np,time
import json
from pathlib import Path
@torch.inference_mode()
def main():
    torch.manual_seed(193); m=Elastic().eval(); x=torch.randn(256,12); h=m.enc(x); m.gate.weight.zero_(); m.gate.bias.zero_(); m.gate.weight[1,0]=1
    old_extra=m.extra; counts=[]
    def extra(v): counts.append(len(v)); return old_extra(v)
    m.extra=extra
    records=[]
    for desired in [0,.25,.5,.75,1]:
        if desired==0: threshold=h[:,0].max()+1
        elif desired==1: threshold=h[:,0].min()-1
        else: threshold=torch.quantile(h[:,0],1-desired)
        m.gate.bias[1]=-threshold; expected=int(m.high_fraction(x)*len(x)); counts.clear(); m.route='adaptive'; a=m(x); executed=sum(counts); counts.clear(); m.route='dense'; b=m(x); dense=sum(counts)
        assert executed==expected and dense==len(x) and torch.allclose(a,b,atol=2e-5,rtol=2e-5)
        m.extra=old_extra; ts={}
        for route in ['adaptive','dense','high','low']:
            m.route=route; z=[]
            for j in range(80):
                t=time.process_time_ns(); m(x); z.append((time.process_time_ns()-t)/1e6)
            ts[route]=float(np.median(z[10:]))
        m.extra=extra
        records.append(dict(requested=desired,expected_high=expected,executed_high=executed,dense_high=dense,max_error=float((a-b).abs().max()),median_forward_ms=ts))
    print(json.dumps(records,indent=2)); Path('scn_v09_skip_test.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__': main()
