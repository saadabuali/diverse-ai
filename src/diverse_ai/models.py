"""Experiment 012-style models: 12 inputs, 8 modes, 12 binary outputs.

The learned full-rank basis is an optimization parameterization, not a
compression proof. Expand once after training for ordinary dense inference.
"""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F

D, K = 12, 8

class SharedBasis(nn.Module):
    def __init__(self, compact=False, orthogonal=True):
        super().__init__()
        a, b = (16, 9) if compact else (27, 19)
        self.enc = nn.Sequential(nn.Linear(D, a, bias=False), nn.Tanh(), nn.Linear(a, b), nn.Tanh())
        self.basis = nn.Linear(b, K * D)
        self.codes = nn.Parameter(torch.randn(K, K-1) * .5)
        if orthogonal:
            self.orthogonalize_initial_basis()

    def effective(self):
        w = self.basis.weight.reshape(K, D, -1)
        b = self.basis.bias.reshape(K, D)
        return (w[:1] + torch.einsum('kr,rdh->kdh', self.codes, w[1:])).reshape(K*D, -1), (b[:1] + self.codes @ b[1:]).flatten()

    @torch.no_grad()
    def orthogonalize_initial_basis(self):
        """Change factor coordinates without changing the effective decoder."""
        w, b = self.effective()
        q = self.codes.new_tensor([[(-1.)**((i & j).bit_count()) for j in range(K)] for i in range(K)])
        inv = q.T / K
        self.basis.weight.copy_(torch.einsum('rk,kdh->rdh', inv, w.reshape(K,D,-1)).reshape_as(self.basis.weight))
        self.basis.bias.copy_((inv @ b.reshape(K,D)).flatten())
        self.codes.copy_(q[:,1:])

    def forward(self, x):
        w, b = self.effective()
        return F.linear(self.enc(x), w, b).reshape(-1, K, D)

    def expand(self):
        return Expanded(self)

class Expanded(nn.Module):
    """Independent inference snapshot, with fixed expanded weights as buffers."""
    def __init__(self, source):
        super().__init__()
        self.enc = copy.deepcopy(source.enc)
        with torch.no_grad():
            w, b = source.effective()
            self.register_buffer('weight', w.detach().clone())
            self.register_buffer('bias', b.detach().clone())
        self.requires_grad_(False)
        self.eval()

    def forward(self, x):
        return F.linear(self.enc(x), self.weight, self.bias).reshape(-1, K, D)

class Dense(nn.Module):
    def __init__(self, compact=False):
        super().__init__()
        a,b = (18,9) if compact else (33,18)
        self.enc = nn.Sequential(nn.Linear(D,a,bias=False),nn.Tanh(),nn.Linear(a,b),nn.Tanh())
        self.out = nn.Linear(b,K*D)

    def forward(self,x):
        return self.out(self.enc(x)).reshape(-1,K,D)

def mixture_nll(logits, targets):
    """Uniform mixture Bernoulli negative log likelihood over observed answers."""
    lp = targets @ logits.transpose(-1,-2) - F.softplus(logits).sum(-1)[:,None,:]
    return -(lp.logsumexp(-1) - math.log(logits.shape[1])).mean()

def tensor_bytes(model):
    return sum(t.numel()*t.element_size() for t in [*model.parameters(),*model.buffers()])
