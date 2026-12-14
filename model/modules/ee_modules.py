from __future__ import annotations

from typing import Optional, Union

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax as np_softmax
from sklearn.metrics import log_loss
import torch
import torch.nn.functional as F


def entropy(x: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(x, dim=-1)
    probs = torch.exp(log_probs)
    return -torch.sum(probs * log_probs, dim=-1)


def max_confidence(x: torch.Tensor) -> torch.Tensor:
    return torch.max(F.softmax(x, dim=-1), dim=-1)[0]


def top12_margin(x: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(x, dim=-1)
    top2 = torch.topk(probs, k=min(2, probs.shape[-1]), dim=-1)[0]
    if top2.shape[-1] == 1:
        return top2[:, 0]
    return top2[:, 0] - top2[:, 1]


def compute_ece(
    references: Union[np.ndarray, torch.Tensor],
    logits_or_probs: Union[np.ndarray, torch.Tensor],
    n_bins: int = 15,
) -> float:
    if isinstance(references, torch.Tensor):
        references = references.detach().cpu().numpy()
    if isinstance(logits_or_probs, torch.Tensor):
        logits_or_probs = logits_or_probs.detach().cpu().numpy()

    refs = np.asarray(references).reshape(-1)
    if refs.size == 0:
        return 0.0
    probs = np.asarray(logits_or_probs, dtype=np.float64)
    if probs.ndim == 2 and not np.allclose(np.sum(probs, axis=-1), 1.0, atol=1e-3):
        probs = np_softmax(probs, axis=-1)

    conf = np.max(probs, axis=-1)
    acc = (np.argmax(probs, axis=-1) == refs).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        prop = float(np.mean(in_bin))
        if prop > 0.0:
            ece += abs(float(np.mean(conf[in_bin])) - float(np.mean(acc[in_bin]))) * prop
    return float(ece)


class TemperatureScaler:

    def __init__(self, temperature: Optional[float] = None) -> None:
        self.temperature = np.ones(1, dtype=np.float64) * (1.0 if temperature is None else float(temperature))

    def temperature_scale(self, logits: np.ndarray) -> np.ndarray:
        return logits / self.temperature[0]

    def transform(self, logits: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        if isinstance(logits, torch.Tensor):
            logits = logits.detach().cpu().numpy()
        return np_softmax(self.temperature_scale(np.asarray(logits, dtype=np.float64)), axis=-1)

    def fit(
        self,
        labels: Union[np.ndarray, torch.Tensor],
        logits: Union[np.ndarray, torch.Tensor],
    ) -> float:
        if isinstance(labels, torch.Tensor):
            labels = labels.detach().cpu().numpy()
        if isinstance(logits, torch.Tensor):
            logits = logits.detach().cpu().numpy()

        y = np.asarray(labels).reshape(-1)
        arr = np.asarray(logits, dtype=np.float64)
        cls_idx = np.arange(arr.shape[-1])

        def compute_temp_nll(temp: np.ndarray) -> float:
            return float(log_loss(y, np_softmax(arr / temp[0], axis=-1), labels=cls_idx))

        res = minimize(compute_temp_nll, x0=self.temperature, method="L-BFGS-B", bounds=[(1e-3, 100.0)])
        if res.success:
            self.temperature = res.x
        return float(self.temperature[0])
