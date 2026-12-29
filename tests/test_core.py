import torch
from diverse_ai.models import SharedBasis,Dense,mixture_nll,tensor_bytes
from diverse_ai.benchmarks import synthetic,binary_ids
from diverse_ai.decoding import gray_blocks,random_blocks,evaluate

torch.set_num_threads(1)

def test_parameter_counts_and_expansion():
    for compact, expected, stored in [(True,1361,5220),(False,2832,11104)]:
        torch.manual_seed(2);a=SharedBasis(compact,False)
        x=torch.randn(32,12);initial=a(x).detach();a.orthogonalize_initial_basis()
        assert sum(p.numel() for p in a.parameters())==expected
        assert torch.allclose(initial,a(x),atol=1e-6,rtol=1e-5)
        e=a.expand();assert tensor_bytes(e)==stored
        torch.testing.assert_close(a(x),e(x))
        with torch.no_grad():a.enc[0].weight.add_(1.)
        torch.testing.assert_close(initial,e(x),atol=1e-6,rtol=1e-5)
    assert sum(p.numel() for p in Dense(True).parameters())==1347
    assert sum(p.numel() for p in Dense(False).parameters())==2832

def test_mixture_loss_and_gradient():
    z=torch.zeros(3,8,12,requires_grad=True);y=torch.zeros(3,8,12)
    loss=mixture_nll(z,y);torch.testing.assert_close(loss,torch.tensor(12*torch.log(torch.tensor(2.)).item()))
    loss.backward();assert torch.isfinite(z.grad).all()

def test_gray_sequence():
    z=torch.arange(1,13,dtype=torch.float32).reshape(1,1,12)
    ids=[int(x.item()) for x in gray_blocks(z)]
    assert len(ids)==len(set(ids))==32
    assert all((a^b).bit_count()==1 for a,b in zip(ids,ids[1:]))
    assert {x^ids[0] for x in ids}==set(range(32))

def test_coverage_counts_distinct_not_repeats():
    target=torch.tensor([[1,2,-1],[0,3,5]])
    r=evaluate([torch.tensor([[1,1],[3,3]]),torch.tensor([[1,4],[5,5]])],target)
    assert r['attempts_per_context']==4
    assert abs(r['coverage_pct']-100*(.5+2/3)/2)<1e-5
    assert r['unique_per_context']==1.5

def test_data_and_random_reproducibility():
    for task in ('factorial','entangled'):
        x,y,xt,yt=synthetic(5,task,64,16)
        ids=binary_ids(yt).sort(-1).values
        assert (ids[:,1:]!=ids[:,:-1]).all()
        assert not (x[:,None]==xt[None,:]).all(-1).any()
        assert torch.equal(x,synthetic(5,task,64,16)[0])
    z=torch.zeros(2,8,12)
    assert all(torch.equal(a,b) for a,b in zip(random_blocks(z,seed=3),random_blocks(z,seed=3)))
