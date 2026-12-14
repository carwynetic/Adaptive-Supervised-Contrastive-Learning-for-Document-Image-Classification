from __future__ import annotations

from typing import Dict, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):

    def __init__(
        self,
        temperature: float = 0.15,
        contrast_mode: str = "all",
        base_temperature: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.contrast_mode = contrast_mode
        self.base_temperature = self.temperature if base_temperature is None else float(base_temperature)

    def forward(
        self,
        features: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        features = features.float()
        device = features.device
        if features.ndim < 3:
            raise ValueError(f"Expected 3D features [B, n_views, D], got {tuple(features.shape)}")
        if features.ndim > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError("Cannot specify both `labels` and `mask`.")
        if labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32, device=device)
        elif labels is not None:
            if labels.shape[0] != batch_size:
                raise ValueError(f"Labels count ({labels.shape[0]}) != batch_size ({batch_size}).")
            target = F.one_hot(labels).float().to(device) if labels.dim() == 1 else labels.float().to(device)
            target = F.normalize(target, p=2, dim=1)
            mask = torch.mm(target, target.T)
        else:
            mask = mask.float().to(device)

        mask.requires_grad = False
        contrast_count = features.shape[1]
        contrast_feature = F.normalize(torch.cat(torch.unbind(features, dim=1), dim=0), p=2, dim=1)

        if self.contrast_mode == "one":
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == "all":
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError(f"Unknown contrast_mode: {self.contrast_mode}")

        anchor_dot_contrast = torch.matmul(anchor_feature, contrast_feature.T) / self.temperature
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        mask = mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.ones_like(mask)
        logits_mask.scatter_(1, torch.arange(batch_size * anchor_count, device=device).view(-1, 1), 0.0)
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-6)

        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        return loss.view(anchor_count, batch_size).mean()


class MultiExitSupConLoss(nn.Module):

    def __init__(
        self,
        exit_layers: Sequence[int] = (1, 4, 8, 10, 12),
        temperature: float = 0.15,
        base_temperature: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.exit_layers = tuple(sorted(int(l) for l in exit_layers))
        self.supcon = SupConLoss(temperature=temperature, base_temperature=base_temperature)

    def forward(
        self,
        projections_input: Union[Dict[int, torch.Tensor], Sequence[Dict[int, torch.Tensor]]],
        labels: torch.Tensor,
    ) -> Dict[int, torch.Tensor]:
        if isinstance(projections_input, (tuple, list)):
            proj_dict = {
                l: torch.stack([view_dict[l] for view_dict in projections_input], dim=1)
                for l in self.exit_layers
            }
        else:
            proj_dict = projections_input
        return {l: self.supcon(proj_dict[l], labels) for l in self.exit_layers}

    def compute_total_loss(self, layer_losses: Dict[int, torch.Tensor]) -> torch.Tensor:
        return sum(layer_losses.values()) / float(max(1, len(layer_losses)))
