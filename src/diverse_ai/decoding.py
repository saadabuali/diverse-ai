"""Candidate generation is separate from reference-set verification.

Gray-code exploration is heuristic, not globally probability-sorted or
exhaustive; candidates can repeat across modes. Coverage counts unique hits.
"""
import torch

@torch.inference_mode()
def gray_blocks(logits, flips=5):
    """Yield one integer-ID candidate per mode per input, per block."""
    if logits.ndim != 3 or not 0 <= flips <= logits.shape[-1] <= 62:
        raise ValueError('Expected [batch,modes,bits] logits with 0 <= flips <= bits <= 62')
    weights = 1 << torch.arange(logits.shape[-1],device=logits.device)
    current = (logits.gt(0).long() * weights).sum(-1)
    ix = logits.abs().topk(flips,dim=-1,largest=False,sorted=True).indices
    masks = 1 << ix
    for r in range(1 << flips):
        if r:
            current = current ^ masks[..., (r & -r).bit_length()-1]
        yield current

@torch.inference_mode()
def random_blocks(logits, blocks=32, seed=0):
    n,k,d = logits.shape
    gen = torch.Generator(device=logits.device).manual_seed(seed)
    weights = 1 << torch.arange(d,device=logits.device)
    rows = torch.arange(n,device=logits.device)[:,None]
    probs = logits.sigmoid()
    for _ in range(blocks):
        mode = torch.randint(k,(n,k),generator=gen,device=logits.device)
        u = torch.rand((n,k,d),generator=gen,device=logits.device)
        yield ((u < probs[rows,mode]).long()*weights).sum(-1)

@torch.inference_mode()
def evaluate(blocks, targets):
    """targets: distinct reference IDs per context, padded by -1 if needed."""
    valid = targets >= 0
    if not bool(valid.any(-1).all()):
        raise ValueError('Every context must have a reference')
    seen = torch.zeros_like(valid)
    attempts = correct = 0
    for ids in blocks:
        hit = (ids[:,:,None] == targets[:,None,:]) & valid[:,None,:]
        seen |= hit.any(1)
        correct += int(hit.any(-1).sum())
        attempts += ids.shape[1]
    unique = seen.sum(-1)
    return {'coverage_pct': 100*float((unique/valid.sum(-1)).mean()),
            'unique_per_context':float(unique.float().mean()),
            'accuracy':correct/(len(targets)*attempts) if attempts else 0.,
            'attempts_per_context':attempts}
