#!/usr/bin/env python3
"""Train two small models and compare decoders on an unseen synthetic split."""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
import torch
from diverse_ai.models import SharedBasis,Dense,mixture_nll,tensor_bytes
from diverse_ai.benchmarks import synthetic,binary_ids
from diverse_ai.decoding import gray_blocks,random_blocks,evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=['factorial','entangled'],default='factorial')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--size',choices=['compact','full'],default='compact')
    p.add_argument('--json',action='store_true')
    a=p.parse_args()
    if a.steps<1:p.error('--steps must be positive')
    torch.set_num_threads(1)
    x,y,xt,yt=synthetic(a.seed,a.task); target=binary_ids(yt)
    rows=[]
    for name,cls in [('SCN',SharedBasis),('Dense',Dense)]:
        torch.manual_seed(a.seed);m=cls(compact=a.size=='compact')
        params=sum(q.numel() for q in m.parameters()); opt=torch.optim.Adam(m.parameters(),lr=.003)
        gen=torch.Generator().manual_seed(a.seed+90000)
        t=time.process_time_ns()
        for _ in range(a.steps):
            ix=torch.randint(len(x),(64,),generator=gen);opt.zero_grad(set_to_none=True)
            loss=mixture_nll(m(x[ix]),y[ix]);loss.backward();opt.step()
        train_ms=(time.process_time_ns()-t)/1e6
        m.eval(); deploy=m.expand() if isinstance(m,SharedBasis) else m
        with torch.inference_mode():
            assert torch.allclose(m(xt),deploy(xt),atol=1e-5,rtol=1e-5)
            for kind in ('random','stream'):
                t=time.process_time_ns(); z=deploy(xt)
                metrics=evaluate(random_blocks(z,seed=a.seed) if kind=='random' else gray_blocks(z),target)
                elapsed=(time.process_time_ns()-t)/1e6
                rows.append(dict(model=name,decoder=kind,params=params,deploy_bytes=tensor_bytes(deploy),train_ms=train_ms,inference_ms=elapsed,**metrics))
    if a.json:print(json.dumps(dict(task=a.task,seed=a.seed,steps=a.steps,rows=rows),indent=2))
    else:
        print(f'DiverseAI demo | {a.task} | seed {a.seed} | {a.steps} equal steps | held-out contexts: {len(xt)}')
        print(f'{"Model":<8} {"Decoder":<8} {"Params":>7} {"Bytes":>7} {"Coverage":>10} {"Unique":>8} {"CPU ms":>9}')
        for r in rows:print(f'{r["model"]:<8} {r["decoder"]:<8} {r["params"]:7d} {r["deploy_bytes"]:7d} {r["coverage_pct"]:9.2f}% {r["unique_per_context"]:8.2f} {r["inference_ms"]:9.2f}')
        print('Single-seed live demonstration; not a reproduction of the historical multi-seed CPU-budget results.')

if __name__=='__main__':main()
