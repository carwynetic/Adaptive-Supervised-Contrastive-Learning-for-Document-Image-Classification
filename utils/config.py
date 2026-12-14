from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch.nn as nn


@dataclass
class Stage1SupConConfig:

    strategy: str = "ep_rec"
    epochs: int = 60
    batch_size: int = 32
    grad_accum_steps: int = 1
    n_views: int = 2
    pk_p: int = 16
    pk_k: int = 2

    temperature: float = 0.15
    base_temperature: float = 0.15
    smoothing_coeff: float = 0.01
    projection_hidden_dim: int = 768
    projection_dim: int = 128

    lr: float = 5e-5
    weight_decay: float = 0.01
    exclude_bias_norm: bool = True
    freeze_word_embeddings: bool = True
    embed_lr_mult: float = 0.1
    projector_lr_mult: float = 10.0
    projector_warmup_epochs: int = 3
    projector_warmup_lr: float = 1e-3

    warmup_ratio: float = 0.1
    warmup_start_lr_ratio: float = 0.1
    eta_min_ratio: float = 0.0
    max_grad_norm: float = 1.0
    early_stopping_patience: int = 12

    token_mask_prob: float = 0.12
    bbox_jitter: int = 8
    brightness_range: Tuple[float, float] = (0.85, 1.15)
    p_blur: float = 0.4
    blur_sigma: Tuple[float, float] = (0.1, 1.2)
    noise_std: float = 5.0
    p_erase: float = 0.25


@dataclass
class Stage2ClassifierConfig:

    epochs: int = 50
    batch_size: int = 32
    eval_batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 0.02
    dropout: float = 0.25
    label_smoothing: float = 0.05


def compute_group_lr_multipliers(num_groups: int) -> List[float]:
    if num_groups <= 1:
        return [1.0]
    return [round(0.25 + 0.75 * (i / float(num_groups - 1)), 4) for i in range(num_groups)]


def build_adamw_param_groups(
    named_parameters: Iterable[Tuple[str, nn.Parameter]],
    lr: float,
    weight_decay: float,
    exclude_bias_norm: bool = True,
    embed_lr_mult: float = 0.1,
    projector_lr_mult: float = 10.0,
    layer_lr_map: Optional[Dict[int, float]] = None,
) -> List[Dict[str, Any]]:
    no_decay_keywords = ("bias", "layernorm", "layer_norm", "batchnorm", "batch_norm", ".norm.")
    buckets: Dict[Tuple[float, float], List[nn.Parameter]] = {}

    for name, param in named_parameters:
        if not param.requires_grad:
            continue
        lname = name.lower()
        is_no_decay = exclude_bias_norm and (
            param.ndim <= 1 or any(kw in lname for kw in no_decay_keywords) or lname.endswith(".norm.weight")
        )
        wd = 0.0 if is_no_decay else float(weight_decay)

        param_lr = float(lr)
        if name.startswith("projection_heads."):
            param_lr = float(lr) * float(projector_lr_mult)
        elif "encoder.layer." in name:
            if layer_lr_map is not None:
                after = name.split("encoder.layer.", 1)[1]
                idx_str = after.split(".", 1)[0]
                layer_num = int(idx_str) + 1 if idx_str.isdigit() else 12
                param_lr = float(layer_lr_map.get(layer_num, lr))
        elif "encoder.rel_pos_" in name:
            if layer_lr_map is not None:
                param_lr = float(layer_lr_map.get(1, lr))
        else:
            param_lr = float(lr) * float(embed_lr_mult)

        buckets.setdefault((param_lr, wd), []).append(param)

    return [{"params": plist, "lr": g_lr, "weight_decay": g_wd} for (g_lr, g_wd), plist in buckets.items() if plist]
