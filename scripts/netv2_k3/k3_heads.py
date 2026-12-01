"""Fresh K3 critic heads. They are not the checkpoint's value head.

Mean head input is cat(field, mean of the 12 mon tokens), the production value input.
Attention head input is cat(field, our active, their active, masked attention pool).
The pool is one learned query dotted with the mon tokens. Fainted keys and our empty
slots are dropped by the mask the caller passes. Unseen opponent slots stay if the
caller keeps them.
"""
from __future__ import annotations

import torch
from torch import nn

from k3_decide import QUERY_STD


def _mlp(d_in: int, vh: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, vh),
        nn.GELU(),
        nn.Linear(vh, vh),
        nn.GELU(),
        nn.Linear(vh, 1),
    )


class MaskedAttnPool(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.q = nn.Parameter(torch.empty(int(d)))
        self.scale = float(d) ** -0.5

    def forward(self, mons: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        x = mons.float()
        scores = torch.einsum("d,bnd->bn", self.q.float(), x) * self.scale
        valid = keep.bool()
        scores = scores.masked_fill(~valid, float("-inf"))
        none = ~valid.any(dim=-1)
        scores = scores.masked_fill(none.unsqueeze(1), 0.0)
        weight = torch.softmax(scores, dim=-1)
        weight = weight.masked_fill(none.unsqueeze(1), 0.0)
        return torch.einsum("bn,bnd->bd", weight, x)


class MeanHead(nn.Module):
    """The production mean, including fainted and empty tokens. `keep` is not an input."""

    def __init__(self, d: int, vh: int):
        super().__init__()
        self.net = _mlp(2 * int(d), int(vh))

    def forward(self, field: torch.Tensor, mons: torch.Tensor) -> torch.Tensor:
        pooled = mons.float().mean(dim=1)
        return self.net(torch.cat([field.float(), pooled], dim=-1)).squeeze(-1)


class AttnHead(nn.Module):
    def __init__(self, d: int, vh: int):
        super().__init__()
        self.pool = MaskedAttnPool(int(d))
        self.net = _mlp(4 * int(d), int(vh))

    def forward(self, field, mons, own, opp, keep) -> torch.Tensor:
        pooled = self.pool(mons, keep)
        v = torch.cat([field.float(), own.float(), opp.float(), pooled], dim=-1)
        return self.net(v).squeeze(-1)


def fresh_heads(d: int, vh: int, seed: int) -> tuple[MeanHead, AttnHead]:
    """CPU modules. Mean head first, then the attention head, then the query is drawn N(0, 0.02).
    Linear weights use PyTorch's default init under `manual_seed(seed)`.
    """
    torch.manual_seed(int(seed))
    mean = MeanHead(d, vh)
    attn = AttnHead(d, vh)
    with torch.no_grad():
        attn.pool.q.normal_(0.0, float(QUERY_STD))
    return mean, attn


def adamw(module: nn.Module, lr: float, decay: float, betas, eps: float) -> torch.optim.AdamW:
    """Decay on rank-2 weights. Biases and the query are rank 1 and are not decayed."""
    decaying, rest = [], []
    for p in module.parameters():
        if not p.requires_grad:
            continue
        (decaying if p.ndim >= 2 else rest).append(p)
    groups = []
    if decaying:
        groups.append({"params": decaying, "weight_decay": float(decay)})
    if rest:
        groups.append({"params": rest, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=float(lr), betas=tuple(betas), eps=float(eps), weight_decay=0.0)
