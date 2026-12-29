import experiment as e
from experiment import torch,np
import json
checks=[]
for seed in [301,302,303]:
    x,y,xt,yt=e.v.data(seed,'entangled')
    for original,variant in [('learned7','fused7'),('compact7','fusedcompact'),('learned7','fused_orthinit'),('compact7','compact_orthinit')]:
        a=e.make(original,seed);b=e.make(variant,seed);aout=a(x[:64]);bout=b(x[:64]);d=float((aout-bout).abs().max().detach());la=e.old.nll(aout,y[:64]);lb=e.old.nll(bout,y[:64]);la.backward();lb.backward()
        # Gradient equality only expected for unchanged parameterization.
        grad=max(float((p.grad-q.grad).abs().max()) for p,q in zip(a.parameters(),b.parameters())) if 'orthinit' not in variant else None
        checks.append(dict(seed=seed,original=original,variant=variant,logit_max=d,loss_abs=float(abs(la-lb).detach()),gradient_max=grad))
        assert d<1e-5
        if grad is not None:assert grad<1e-5
routes=[]
for seed in [301,302,303,401,402,403]:
    _,_,x,y=e.route_data(seed)
    for t in [0,17,127,255]:
        costs=[];w=x[t].numpy().astype('float64')+1.1
        for bits in e.routebits:
            i=j=0;cost=0
            for bit in bits.astype(int):
                cost+=w[e.edgegroup[i,j,bit]]+e.edgebase[i,j,bit]
                if bit:i+=1
                else:j+=1
            assert (i,j)==(6,6);costs.append(cost)
        expected=set(np.argsort(costs)[:8].tolist());actual=set((y[t]@e.BF).long().tolist());expected_ids=set(e.RID[list(expected)].tolist());assert expected_ids==actual
        routes.append(dict(seed=seed,index=t,passed=True))
print(json.dumps(dict(equivalence=checks,route_reference_checks=routes),indent=2))
