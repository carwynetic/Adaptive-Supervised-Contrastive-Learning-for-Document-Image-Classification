from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConProjector(nn.Module):

    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: Optional[int] = None,
        out_dim: int = 128,
        num_layers: int = 2,
        dropout_prob: float = 0.0,
        l2_normalize: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim or in_dim)
        self.out_dim = int(out_dim)
        self.l2_normalize = bool(l2_normalize)

        layers: list[nn.Module] = [nn.LayerNorm(self.in_dim)]
        current_dim = self.in_dim
        for _ in range(max(1, int(num_layers)) - 1):
            layers.append(nn.Linear(current_dim, self.hidden_dim, bias=True))
            layers.append(nn.LayerNorm(self.hidden_dim))
            layers.append(nn.GELU())
            if dropout_prob > 0.0:
                layers.append(nn.Dropout(float(dropout_prob)))
            current_dim = self.hidden_dim

        layers.append(nn.Linear(current_dim, self.out_dim, bias=False))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.mlp(x)
        if self.l2_normalize:
            z = F.normalize(z, p=2, dim=-1)
        return z
