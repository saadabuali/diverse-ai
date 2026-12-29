"""Reference generator adapted from Experiment 008 (not real-world data)."""
import math
import torch


def binary_ids(y):
    return (y.long() * (1 << torch.arange(y.shape[-1],device=y.device))).sum(-1)


def synthetic(seed=0, task='factorial', ntrain=1536, ntest=256):
    if task not in ('factorial','entangled') or min(ntrain,ntest)<1:
        raise ValueError('Choose factorial or entangled and positive split sizes')
    g = torch.Generator().manual_seed(8000+seed+1000*(task=='entangled'))
    w=torch.randn(12,24,generator=g)/math.sqrt(12); b=torch.randn(24,generator=g)*.25
    if task=='factorial':
        v=torch.randn(24,12,generator=g)/math.sqrt(24); c=torch.randn(12,generator=g)*.15
    else:
        v=torch.randn(8,24,12,generator=g)/math.sqrt(24); c=torch.randn(8,12,generator=g)*.15
    xs=[];ys=[];count=0
    while count<ntrain+ntest:
        x=torch.randn(2048,12,generator=g);h=torch.tanh(x@w+b)
        if task=='factorial':
            base=h@v+c>0
            flips=((torch.arange(8)[:,None]>>torch.arange(3))&1).bool().repeat_interleave(4,dim=1)
            y=base[:,None,:]^flips[None,:,:]
        else:
            y=torch.einsum('nh,khd->nkd',h,v)+c>0
        ids=binary_ids(y).sort(-1).values;good=(ids[:,1:]!=ids[:,:-1]).all(-1)
        xs.append(x[good]);ys.append(y[good].float());count+=int(good.sum())
    x=torch.cat(xs)[:ntrain+ntest]; y=torch.cat(ys)[:len(x)]
    order=torch.rand(len(x),8,generator=g).argsort(-1)
    y=y.gather(1,order[:,:,None].expand(-1,-1,12))
    return x[:ntrain],y[:ntrain],x[ntrain:],y[ntrain:]
