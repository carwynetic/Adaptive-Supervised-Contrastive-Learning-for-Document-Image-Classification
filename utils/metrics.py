from __future__ import annotations

from typing import Dict, Optional, Sequence, Union

import numpy as np
from scipy.special import log_softmax, softmax
from sklearn.metrics import f1_score
import torch
import torch.nn as nn

from model.modules.ee_modules import compute_ece


def to_numpy_1d(arr: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr).reshape(-1)


def to_numpy_2d(arr: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr, dtype=np.float64)


def compute_accuracy(labels: Union[np.ndarray, torch.Tensor], logits: Union[np.ndarray, torch.Tensor]) -> float:
    y = to_numpy_1d(labels)
    return float(np.mean(np.argmax(to_numpy_2d(logits), axis=-1) == y)) if y.size > 0 else 0.0


def compute_f1_macro(labels: Union[np.ndarray, torch.Tensor], logits: Union[np.ndarray, torch.Tensor]) -> float:
    y = to_numpy_1d(labels)
    return float(f1_score(y, np.argmax(to_numpy_2d(logits), axis=-1), average="macro", zero_division=0)) if y.size > 0 else 0.0


def compute_f1_micro(labels: Union[np.ndarray, torch.Tensor], logits: Union[np.ndarray, torch.Tensor]) -> float:
    y = to_numpy_1d(labels)
    return float(f1_score(y, np.argmax(to_numpy_2d(logits), axis=-1), average="micro", zero_division=0)) if y.size > 0 else 0.0


def compute_nll(labels: Union[np.ndarray, torch.Tensor], logits: Union[np.ndarray, torch.Tensor]) -> float:
    y = to_numpy_1d(labels).astype(np.int64)
    if y.size == 0:
        return 0.0
    log_p = log_softmax(to_numpy_2d(logits), axis=-1)
    return float(-np.mean(log_p[np.arange(y.size), y]))


def compute_brier_score(labels: Union[np.ndarray, torch.Tensor], logits: Union[np.ndarray, torch.Tensor]) -> float:
    y = to_numpy_1d(labels).astype(np.int64)
    if y.size == 0:
        return 0.0
    probs = softmax(to_numpy_2d(logits), axis=-1)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(y.size), y] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=-1)))


def compute_aurc(labels: Union[np.ndarray, torch.Tensor], logits: Union[np.ndarray, torch.Tensor]) -> float:
    y = to_numpy_1d(labels)
    n = y.size
    if n == 0:
        return 0.0
    probs = softmax(to_numpy_2d(logits), axis=-1)
    order = np.argsort(-np.max(probs, axis=-1), kind="mergesort")
    residuals = (np.argmax(probs, axis=-1) != y).astype(np.float64)[order]
    risks = np.cumsum(residuals) / np.arange(1, n + 1, dtype=np.float64)
    return float(np.mean(risks))


def compute_classification_metrics(
    labels: Union[np.ndarray, torch.Tensor],
    logits: Union[np.ndarray, torch.Tensor],
    n_bins: int = 15,
) -> Dict[str, float]:
    y = to_numpy_1d(labels)
    arr = to_numpy_2d(logits)
    probs = softmax(arr, axis=-1)
    log_p = log_softmax(arr, axis=-1)
    acc_01 = compute_accuracy(y, arr)
    return {
        "accuracy": acc_01 * 100.0,
        "accuracy_01": acc_01,
        "f1_macro": compute_f1_macro(y, arr),
        "f1_micro": compute_f1_micro(y, arr),
        "ece": float(compute_ece(y, arr, n_bins=n_bins)),
        "nll": compute_nll(y, arr),
        "brier": compute_brier_score(y, arr),
        "aurc": compute_aurc(y, arr),
        "avg_confidence": float(np.mean(np.max(probs, axis=-1))) if y.size > 0 else 0.0,
        "avg_entropy": float(np.mean(-np.sum(probs * log_p, axis=-1))) if y.size > 0 else 0.0,
    }


def count_subgraph_params_for_exit(model: nn.Module, exit_layer: int) -> int:
    base = model.backbone.model if (hasattr(model, "backbone") and hasattr(model.backbone, "model")) else model

    total = 0
    for name, p in base.named_parameters():
        if name.startswith("encoder.layer."):
            parts = name.split(".")
            if len(parts) > 2 and parts[2].isdigit() and (int(parts[2]) + 1) <= exit_layer:
                total += p.numel()
        elif name.startswith("encoder."):
            if exit_layer >= 1:
                total += p.numel()
        else:
            total += p.numel()

    if hasattr(model, "exit_heads") and str(exit_layer) in model.exit_heads:
        total += sum(p.numel() for p in model.exit_heads[str(exit_layer)].parameters())
    return max(1, total)


def compute_subgraph_param_ratios(model: nn.Module, exit_layers: Sequence[int]) -> Dict[int, float]:
    sorted_layers = sorted(int(l) for l in exit_layers)
    if not sorted_layers:
        return {}
    counts = {l: count_subgraph_params_for_exit(model, l) for l in sorted_layers}
    full_count = float(count_subgraph_params_for_exit(model, 12))
    return {l: float(counts[l]) / full_count for l in sorted_layers}


def compute_true_flops_ratios(exit_layers: Sequence[int], num_encoder_layers: int = 12) -> Dict[int, float]:
    emb_frac = 0.0027
    layer_frac = (1.0 - emb_frac) / float(max(1, num_encoder_layers))
    return {int(l): min(1.0, emb_frac + max(0, int(l)) * layer_frac) for l in exit_layers}


def compute_efficiency_metrics(
    exit_distribution_pct: Dict[int, float],
    exit_layers: Sequence[int],
    param_ratios: Optional[Dict[int, float]] = None,
    num_encoder_layers: int = 12,
) -> Dict[str, float]:
    sorted_layers = sorted(int(l) for l in exit_layers)
    num_exits = max(1, len(sorted_layers))
    fracs = {l: float(exit_distribution_pct.get(l, 0.0)) / 100.0 for l in sorted_layers}

    avg_exit_layer = sum(l * fracs[l] for l in sorted_layers)
    layer_savings_pct = (1.0 - avg_exit_layer / float(max(1, num_encoder_layers))) * 100.0

    flops_ratios = compute_true_flops_ratios(sorted_layers, num_encoder_layers=num_encoder_layers)
    true_flops_used = sum(fracs[l] * flops_ratios[l] for l in sorted_layers)
    true_flops_reduction = (1.0 - true_flops_used) * 100.0

    rel_latency_used = sum(fracs[l] * ((idx + 1) / float(num_exits)) for idx, l in enumerate(sorted_layers))
    relative_latency_reduction = (1.0 - rel_latency_used) * 100.0

    if param_ratios:
        params_used = sum(fracs[l] * float(param_ratios.get(l, 1.0)) for l in sorted_layers)
        params_reduction = (1.0 - params_used) * 100.0
    else:
        params_reduction = true_flops_reduction

    return {
        "avg_exit_layer": float(avg_exit_layer),
        "layer_savings_percent": float(layer_savings_pct),
        "true_flops_reduction": float(true_flops_reduction),
        "params_reduction": float(params_reduction),
        "relative_latency_reduction": float(relative_latency_reduction),
    }
