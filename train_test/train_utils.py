from __future__ import annotations

import math
import os
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_processing.data_processing import (
    MultimodalCollator,
    PKBatchSampler,
    RVLCDIPCachedDataset,
    get_transforms,
)
from model.DIC import DIC
from utils.config import Stage1SupConConfig


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SeededWorkerInit:

    def __init__(self, base_seed: int) -> None:
        self.base_seed = int(base_seed)

    def __call__(self, worker_id: int) -> None:
        info = torch.utils.data.get_worker_info()
        w_seed = (int(info.seed) if info is not None else (self.base_seed + int(worker_id))) % (2**32)
        random.seed(w_seed)
        np.random.seed(w_seed)
        torch.manual_seed(w_seed)


def resolve_device(device_str: str) -> torch.device:
    if device_str == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_str)


def amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def save_atomic(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def reset_cuda_peak(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def read_cuda_peak_mb(device: torch.device) -> Tuple[float, float]:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        alloc = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        res = float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0)
        return alloc, res
    return 0.0, 0.0


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.1,
    warmup_start_ratio: float = 0.1,
    eta_min_ratio: float = 0.0,
) -> torch.optim.lr_scheduler.LambdaLR:
    total = max(1, int(total_steps))
    warmup = int(total * warmup_ratio) if warmup_ratio > 0.0 and total > 1 else 0

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return warmup_start_ratio + (1.0 - warmup_start_ratio) * float(step + 1) / float(warmup)
        prog = min(1.0, max(0.0, float(step - warmup) / float(max(1, total - warmup))))
        cos = 0.5 * (1.0 + math.cos(math.pi * prog))
        return eta_min_ratio + (1.0 - eta_min_ratio) * cos

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def optimizer_step_safe(
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    scaler: torch.amp.GradScaler,
    params: Sequence[nn.Parameter],
    max_grad_norm: float,
    use_scaler: bool,
) -> None:
    if use_scaler:
        scaler.unscale_(optimizer)
        if max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None and scaler.get_scale() >= scale_before:
            scheduler.step()
    else:
        if max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()


def build_contrastive_loader(
    data_dir: Union[str, Path],
    s1_cfg: Stage1SupConConfig,
    seed: int,
    num_workers: int,
    preload_images: bool,
    config_dir: Optional[Union[str, Path]] = None,
) -> DataLoader:
    tf = get_transforms(
        brightness_range=s1_cfg.brightness_range,
        p_blur=s1_cfg.p_blur,
        blur_sigma=s1_cfg.blur_sigma,
        noise_std=s1_cfg.noise_std,
        p_erase=s1_cfg.p_erase,
    )
    ds = RVLCDIPCachedDataset(
        data_dir=data_dir,
        split="train",
        transform=tf,
        is_contrastive=True,
        n_views=s1_cfg.n_views,
        bbox_jitter=s1_cfg.bbox_jitter,
        preload_images=preload_images,
    )
    collator = MultimodalCollator(
        config_dir=config_dir,
        max_length=512,
        token_mask_prob=s1_cfg.token_mask_prob,
    )
    pin = torch.cuda.is_available()
    w_init = SeededWorkerInit(seed) if num_workers > 0 else None
    gen = torch.Generator().manual_seed(seed)
    labels = [int(r["label"]) for r in ds.records]
    sampler = PKBatchSampler(labels, p=s1_cfg.pk_p, k=s1_cfg.pk_k, seed=seed)
    return DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=pin,
        generator=gen,
        worker_init_fn=w_init,
    )


def build_clean_loader(
    data_dir: Union[str, Path],
    split: str,
    batch_size: int,
    seed: int,
    num_workers: int,
    preload_images: bool,
    shuffle: bool = False,
    config_dir: Optional[Union[str, Path]] = None,
) -> DataLoader:
    ds = RVLCDIPCachedDataset(
        data_dir=data_dir,
        split=split,
        transform=None,
        is_contrastive=False,
        preload_images=preload_images,
    )
    collator = MultimodalCollator(config_dir=config_dir, max_length=512, token_mask_prob=0.0)
    pin = torch.cuda.is_available()
    gen = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=pin,
        drop_last=False,
        generator=gen,
    )


def move_view(view: Dict[str, Any], device: torch.device) -> Dict[str, torch.Tensor]:
    out = {
        "input_ids": view["input_ids"].to(device, non_blocking=True),
        "bbox": view["bbox"].to(device, non_blocking=True),
        "pixel_values": view["pixel_values"].to(device, non_blocking=True),
    }
    if view.get("attention_mask") is not None:
        out["attention_mask"] = view["attention_mask"].to(device, non_blocking=True)
    return out


@torch.no_grad()
def extract_clean_pooled_features(
    model: DIC,
    loader: Any,
    layers: Sequence[int],
    device: torch.device,
    use_amp: bool,
    amp_dt: torch.dtype,
) -> Tuple[Dict[int, torch.Tensor], torch.Tensor]:
    was_training = model.training
    model.eval()
    target_layers = tuple(sorted(int(l) for l in layers))
    feats_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    labels_buf: List[torch.Tensor] = []

    amp_enabled = use_amp and device.type == "cuda"
    for batch in loader:
        inputs = move_view(batch, device)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_enabled):
            bb_out = model.backbone(**inputs)
            for l in target_layers:
                pooled = model.pool_features(bb_out.hidden_states[l], bb_out.valid_text_mask, bb_out.text_len)
                feats_buf[l].append(pooled.detach().float().cpu())
        labels_buf.append(batch["labels"].detach().cpu().long())

    if was_training:
        model.train()
        if model.is_encoder_frozen:
            model.backbone.eval()

    feats = {l: torch.cat(feats_buf[l], dim=0) for l in target_layers}
    labels = torch.cat(labels_buf, dim=0)
    return feats, labels
