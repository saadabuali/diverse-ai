import json
from unittest.mock import patch
from scn_v10_experiment import Basis,RANKS,torch,F
m=Basis(7,True).eval(); x=torch.randn(256,12); results=[]
with torch.inference_mode():
    h=m.enc(x); b=m.basis(h).reshape(-1,8,12)
    for r in RANKS:
        m.route=r; observed=[]; linear=F.linear
        def wrapped(x,w,b=None):
            observed.append([int(w.shape[0]),int(w.shape[1])]); return linear(x,w,b)
        with patch('torch.nn.functional.linear',side_effect=wrapped): actual=m(x)
        expected=b[:,:1]+m.codes[:,:r]@b[:,1:r+1]
        err=float((actual-expected).abs().max()); assert torch.allclose(actual,expected,atol=1e-5,rtol=1e-5)
        assert observed[-1][0]==(r+1)*12
        results.append(dict(rank=r,linear_shapes=observed,max_error=err,macs=12*27+27*19+19*12*(r+1)+8*12*r))
print(json.dumps(results,indent=2)); open('prefix_check.json','w').write(json.dumps(results,indent=2))
