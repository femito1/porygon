"""Fresh K4 critics. Neither is the checkpoint value head.

The public head reads cat(field, mean of the 12 mon tokens), the production value input.
The privileged head reads that same stopped trunk vector plus the opponent's static set.
The set is 6 mons by 8 ids: species, item, ability, four moves, tera.
"""
from __future__ import annotations

import torch
from torch import nn

from k4_decide import EMBED, VALUE_HIDDEN, Z_FIELDS, Z_MONS


def _mlp(d_in: int, vh: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, vh),
        nn.GELU(),
        nn.Linear(vh, vh),
        nn.GELU(),
        nn.Linear(vh, 1),
    )


class PublicHead(nn.Module):
    def __init__(self, d: int, vh: int):
        super().__init__()
        self.net = _mlp(2 * int(d), int(vh))

    def forward(self, field: torch.Tensor, mons: torch.Tensor) -> torch.Tensor:
        pooled = mons.float().mean(dim=1)
        return self.net(torch.cat([field.float(), pooled], dim=-1)).squeeze(-1)


class PrivHead(nn.Module):
    def __init__(self, d: int, vh: int, sizes: dict[str, int], embed: int = EMBED):
        super().__init__()
        self.emb = nn.ModuleDict({
            name: nn.Embedding(int(n), int(embed)) for name, n in sizes.items()
        })
        self.order = ("species", "item", "ability", "move", "move", "move", "move", "tera")
        if tuple(self.emb.keys()) != ("species", "item", "ability", "move", "tera"):
            raise ValueError("embedding order")
        self.net = _mlp(2 * int(d) + Z_MONS * Z_FIELDS * int(embed), int(vh))

    def forward(self, field: torch.Tensor, mons: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if z.shape[-2:] != (Z_MONS, Z_FIELDS):
            raise ValueError(f"z shape {tuple(z.shape)}")
        ids = z.long()
        cols = []
        for i, name in enumerate(self.order):
            cols.append(self.emb[name](ids[..., i]))
        flat = torch.cat(cols, dim=-1).flatten(1)
        pooled = mons.float().mean(dim=1)
        return self.net(torch.cat([field.float(), pooled, flat], dim=-1)).squeeze(-1)


def fresh_heads(d: int, vh: int, sizes: dict[str, int], seed: int) -> tuple[PublicHead, PrivHead]:
    """CPU modules. Public head first, then the privileged head, under manual_seed(seed)."""
    torch.manual_seed(int(seed))
    pub = PublicHead(d, vh)
    priv = PrivHead(d, vh, sizes)
    return pub, priv


def adamw(module: nn.Module, lr: float, decay: float, betas, eps: float) -> torch.optim.AdamW:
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
