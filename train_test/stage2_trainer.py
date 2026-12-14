from __future__ import annotations

import math
import time
from typing import Any, Dict

import torch
import torch.nn as nn

from model.DIC import DIC
from model.modules.ee_modules import compute_ece
from train_test.train_utils import (
    build_cosine_scheduler,
    extract_clean_pooled_features,
    read_cuda_peak_mb,
    reset_cuda_peak,
)
from utils.config import Stage2ClassifierConfig


def run_stage2_cached(
    model: DIC,
    train_clean_loader: Any,
    val_clean_loader: Any,
    s2_cfg: Stage2ClassifierConfig,
    seed: int,
    device: torch.device,
    use_amp: bool,
    amp_dt: torch.dtype,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    reset_cuda_peak(device)
    model.freeze_encoder()
    stage2_layers = model.exit_layers
    model.set_exit_heads(stage2_layers, dropout_prob=s2_cfg.dropout)

    tr_feats, tr_labels = extract_clean_pooled_features(model, train_clean_loader, stage2_layers, device, use_amp, amp_dt)
    va_feats, va_labels = extract_clean_pooled_features(model, val_clean_loader, stage2_layers, device, use_amp, amp_dt)

    tr_labels_dev = tr_labels.to(device)
    va_labels_dev = va_labels.to(device)
    tr_feats_dev = {l: tr_feats[l].to(device) for l in stage2_layers}
    va_feats_dev = {l: va_feats[l].to(device) for l in stage2_layers}

    n_train = int(tr_labels.numel())
    bs = max(1, min(int(s2_cfg.batch_size), n_train))
    steps_per_ep = max(1, math.ceil(n_train / bs))
    total_steps = max(1, int(s2_cfg.epochs) * steps_per_ep)

    ce_train = nn.CrossEntropyLoss(label_smoothing=float(s2_cfg.label_smoothing))
    ce_val = nn.CrossEntropyLoss()

    opts: Dict[int, torch.optim.Optimizer] = {}
    scheds: Dict[int, torch.optim.lr_scheduler._LRScheduler] = {}
    best_states: Dict[int, Dict[str, torch.Tensor]] = {}
    best_metrics: Dict[int, Dict[str, float]] = {}

    for l in stage2_layers:
        head = model.exit_heads[str(l)].to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=float(s2_cfg.lr), weight_decay=float(s2_cfg.weight_decay))
        opts[l] = opt
        scheds[l] = build_cosine_scheduler(opt, total_steps=total_steps, warmup_ratio=0.05)
        best_metrics[l] = {"val_nll": float("inf"), "val_acc": -1.0, "val_ece": 1.0, "best_epoch": 0}

    gen = torch.Generator(device=device).manual_seed(seed + 777)

    for ep in range(1, int(s2_cfg.epochs) + 1):
        perm = torch.randperm(n_train, generator=gen, device=device)

        for l in stage2_layers:
            head = model.exit_heads[str(l)]
            head.train()
            x_tr = tr_feats_dev[l]
            for start in range(0, n_train, bs):
                idx = perm[start : start + bs]
                opts[l].zero_grad(set_to_none=True)
                loss = ce_train(head(x_tr[idx]), tr_labels_dev[idx])
                loss.backward()
                opts[l].step()
                scheds[l].step()

            head.eval()
            with torch.no_grad():
                val_logits = head(va_feats_dev[l])
                val_nll = float(ce_val(val_logits, va_labels_dev).item())
                val_acc = float((val_logits.argmax(dim=-1) == va_labels_dev).float().mean().item() * 100.0)
                val_ece = float(compute_ece(va_labels, val_logits))

            prev_best = best_metrics[l]
            if (val_nll < prev_best["val_nll"] - 1e-6) or (
                abs(val_nll - prev_best["val_nll"]) <= 1e-6 and val_acc > prev_best["val_acc"]
            ):
                best_metrics[l] = {
                    "val_nll": val_nll,
                    "val_acc": val_acc,
                    "val_ece": val_ece,
                    "best_epoch": ep,
                }
                best_states[l] = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    for l in stage2_layers:
        if l in best_states:
            model.exit_heads[str(l)].load_state_dict(best_states[l])

    elapsed = time.perf_counter() - t0
    summary_str = " | ".join(f"L{l}:{best_metrics[l]['val_acc']:.2f}%(ep{best_metrics[l]['best_epoch']})" for l in stage2_layers)
    print(f"[Stage 2 Cached] Done in {elapsed:.1f}s | {summary_str}")

    s2_vram_alloc_mb, s2_vram_res_mb = read_cuda_peak_mb(device)
    return {
        "stage2_layers": list(stage2_layers),
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_alloc_mb": round(s2_vram_alloc_mb, 2),
        "peak_vram_res_mb": round(s2_vram_res_mb, 2),
        "per_exit_best": {str(l): best_metrics[l] for l in stage2_layers},
    }
