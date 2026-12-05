from __future__ import annotations

import datetime
import gc
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler

from data_processing.data_processing import (
    MultimodalCollator,
    PKBatchSampler,
    RVLCDIPCachedDataset,
    get_smooth_labels,
    get_transforms,
)
from model.DIC import DIC
from model.DIC_without_groupwise import DICWithoutGroupwise
from model.modules.ee_modules import EarlyExitPolicy, ExitConfig, TemperatureScaler, compute_ece
from model.modules.layoutlmv3 import (
    LayoutLMv3EEForSequenceClassification,
    _DEFAULT_CHECKPOINT_DIR,
    _ensure_local_checkpoint,
)
from utils.config import build_adamw_param_groups
from utils.gradient_conflict import (
    GradientConflictProber,
    compute_2d_loss_landscape,
    enable_layoutlmv3_checkpointing,
    extract_shared_layer_param_groups,
)
from utils.lars_wrapper import LARSWrapper
from utils.losses import MultiExitCELoss, MultiExitSupConLoss


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        cpu_st = state["torch_cpu"]
        if isinstance(cpu_st, torch.Tensor):
            torch.set_rng_state(cpu_st.cpu().to(torch.uint8))
    if torch.cuda.is_available() and "torch_cuda" in state:
        cuda_states = state["torch_cuda"]
        if isinstance(cuda_states, list) and len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) if isinstance(s, torch.Tensor) else s for s in cuda_states])


class _SeededWorkerInit:
    def __init__(self, base_seed: int) -> None:
        self.base_seed = int(base_seed)

    def __call__(self, worker_id: int) -> None:
        w_seed = (self.base_seed + worker_id) % (2**32)
        random.seed(w_seed)
        np.random.seed(w_seed)
        torch.manual_seed(w_seed)


class _RankShardBatchSampler:
    def __init__(self, base_sampler: Any, rank: int, world_size: int) -> None:
        self.base_sampler = base_sampler
        self.rank = int(rank)
        self.world_size = int(world_size)

    def set_epoch(self, epoch: int) -> None:
        if hasattr(self.base_sampler, "set_epoch"):
            self.base_sampler.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.base_sampler)

    def __iter__(self):
        for batch in self.base_sampler:
            n = len(batch)
            per = n // self.world_size
            rem = n % self.world_size
            start = self.rank * per + min(self.rank, rem)
            end = start + per + (1 if self.rank < rem else 0)
            yield batch[start:end]


def _ddp_context(device_str: str) -> Tuple[bool, int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        use_cuda = device_str == "cuda" and torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(local_rank)
            dev = torch.device(f"cuda:{local_rank}")
        else:
            dev = torch.device("cpu")
        if not dist.is_initialized():
            kwargs: Dict[str, Any] = {
                "backend": "nccl" if use_cuda else "gloo",
                "timeout": datetime.timedelta(hours=4),
            }
            if use_cuda and "device_id" in inspect.signature(dist.init_process_group).parameters:
                kwargs["device_id"] = dev
            dist.init_process_group(**kwargs)
        return True, rank, local_rank, world_size, dev
    return False, 0, 0, 1, _resolve_device(device_str)


def _ddp_gather_tensor(t: torch.Tensor, rank: int, world_size: int) -> Tuple[torch.Tensor, int, int]:
    if world_size <= 1:
        return t, 0, int(t.size(0))
    local_n = torch.tensor([t.size(0)], device=t.device, dtype=torch.long)
    sizes = [torch.zeros_like(local_n) for _ in range(world_size)]
    dist.all_gather(sizes, local_n)
    size_ints = [int(s.item()) for s in sizes]
    max_n = max(size_ints)
    if t.size(0) < max_n:
        pad_shape = (max_n - int(t.size(0)),) + tuple(t.shape[1:])
        t_pad = torch.cat([t, torch.zeros(pad_shape, device=t.device, dtype=t.dtype)], dim=0)
    else:
        t_pad = t.contiguous()
    buf = [torch.empty_like(t_pad) for _ in range(world_size)]
    dist.all_gather(buf, t_pad)
    parts = [buf[r][:size_ints[r]] for r in range(world_size)]
    start = sum(size_ints[:rank])
    end = start + size_ints[rank]
    return torch.cat(parts, dim=0), start, end


def _ddp_allreduce_grads(params: Sequence[nn.Parameter], op: Any) -> None:
    for p in params:
        if p.grad is not None:
            dist.all_reduce(p.grad, op=op)


def _save_checkpoint_atomic(state: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


def _split_sequential_group_named_params(
    model: DIC,
    group_specs: Sequence[Tuple[str, int, int]],
) -> Dict[str, List[Tuple[str, nn.Parameter]]]:
    grouped: Dict[str, List[Tuple[str, nn.Parameter]]] = {g_name: [] for g_name, _, _ in group_specs}
    first_group = group_specs[0][0]
    first_transformer_group = next(
        (g_name for g_name, _, target_exit in group_specs if target_exit >= 1),
        first_group,
    )
    exit_to_group = {target_exit: g_name for g_name, _, target_exit in group_specs}

    for name, param in model.named_parameters():
        if name.startswith("exit_heads."):
            continue
        if name.startswith("projection_heads."):
            parts = name.split(".")
            layer_id = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else group_specs[-1][2]
            target_g = exit_to_group.get(layer_id, group_specs[-1][0])
            grouped[target_g].append((name, param))
            continue
        if "encoder.layer." in name:
            after = name.split("encoder.layer.", 1)[1]
            idx_str = after.split(".", 1)[0]
            layer_num = int(idx_str) + 1 if idx_str.isdigit() else 12
            assigned = group_specs[-1][0]
            for g_name, prev_exit, target_exit in group_specs:
                if prev_exit < layer_num <= target_exit:
                    assigned = g_name
                    break
            grouped[assigned].append((name, param))
            continue
        if "encoder.rel_pos_" in name:
            grouped[first_transformer_group].append((name, param))
            continue
        grouped[first_group].append((name, param))
    return grouped


def _split_groupwise_named_params(
    model: DIC,
    split_layer: int = 4,
) -> Tuple[List[Tuple[str, nn.Parameter]], List[Tuple[str, nn.Parameter]]]:
    g1_named: List[Tuple[str, nn.Parameter]] = []
    g2_named: List[Tuple[str, nn.Parameter]] = []
    for name, param in model.named_parameters():
        if name.startswith("exit_heads."):
            continue
        if name.startswith("projection_heads."):
            parts = name.split(".")
            layer_id = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 12
            if layer_id <= split_layer:
                g1_named.append((name, param))
            else:
                g2_named.append((name, param))
            continue
        if "encoder.layer." in name:
            after = name.split("encoder.layer.", 1)[1]
            idx_str = after.split(".", 1)[0]
            layer_num = int(idx_str) + 1 if idx_str.isdigit() else 12
            if layer_num <= split_layer:
                g1_named.append((name, param))
            else:
                g2_named.append((name, param))
        else:
            g1_named.append((name, param))
    return g1_named, g2_named


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_str)


def _init_exp3_distributed(device_str: str) -> Tuple[bool, int, int, int, torch.device, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size <= 1:
        return False, 0, 0, 1, _resolve_device(device_str), False
    use_cuda = device_str != "cpu" and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank)
        dev = torch.device(f"cuda:{local_rank}")
        backend = "nccl"
    else:
        dev = torch.device("cpu")
        backend = "gloo"
    we_init = False
    if not dist.is_initialized():
        if use_cuda:
            try:
                dist.init_process_group(backend=backend, timeout=datetime.timedelta(hours=4), device_id=dev)
            except TypeError:
                dist.init_process_group(backend=backend, timeout=datetime.timedelta(hours=4))
        else:
            dist.init_process_group(backend=backend, timeout=datetime.timedelta(hours=4))
        we_init = True
    return True, rank, local_rank, world_size, dev, we_init


def _dist_gather_counts(local_n: int, device: torch.device, world_size: int) -> List[int]:
    t_loc = torch.tensor([int(local_n)], dtype=torch.long, device=device)
    t_list = [torch.zeros_like(t_loc) for _ in range(world_size)]
    dist.all_gather(t_list, t_loc)
    return [int(x.item()) for x in t_list]


def _dist_all_gather_varlen(
    local_tensor: torch.Tensor,
    device: torch.device,
    counts: Sequence[int],
) -> torch.Tensor:
    max_n = max(counts)
    cur_n = int(local_tensor.size(0))
    if cur_n < max_n:
        pad_shape = (max_n - cur_n,) + tuple(local_tensor.shape[1:])
        pad_t = torch.zeros(pad_shape, dtype=local_tensor.dtype, device=device)
        send_t = torch.cat([local_tensor.contiguous(), pad_t], dim=0)
    else:
        send_t = local_tensor.contiguous()
    recv_list = [torch.empty_like(send_t) for _ in range(len(counts))]
    dist.all_gather(recv_list, send_t)
    return torch.cat([buf[:cnt] for buf, cnt in zip(recv_list, counts)], dim=0)


class _DistributedShardBatchSampler(Sampler[List[int]]):
    def __init__(self, base_sampler: PKBatchSampler, rank: int, world_size: int) -> None:
        self.base_sampler = base_sampler
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))

    def set_epoch(self, epoch: int) -> None:
        self.base_sampler.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.base_sampler)

    def __iter__(self):
        for batch_indices in self.base_sampler:
            yield batch_indices[self.rank :: self.world_size]


def _slice_raw_views_and_labels(
    views_raw: Sequence[Dict[str, Any]],
    labels: torch.Tensor,
    indices: Sequence[int],
) -> Tuple[List[Dict[str, Any]], torch.Tensor]:
    idx_t = torch.as_tensor(list(indices), dtype=torch.long)
    sub_views: List[Dict[str, Any]] = []
    for vr in views_raw:
        sv: Dict[str, Any] = {
            "input_ids": vr["input_ids"][idx_t],
            "bbox": vr["bbox"][idx_t],
            "pixel_values": vr["pixel_values"][idx_t],
        }
        if vr.get("attention_mask") is not None:
            sv["attention_mask"] = vr["attention_mask"][idx_t]
        sub_views.append(sv)
    return sub_views, labels[idx_t.to(labels.device)]


def _amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def _count_subgraph_params(model: nn.Module, exit_layer: int) -> int:
    if hasattr(model, "layoutlmv3"):
        base = model.layoutlmv3
    elif hasattr(model, "backbone") and hasattr(model.backbone, "model"):
        base = model.backbone.model
    else:
        base = model

    total = 0
    for name, p in base.named_parameters():
        if "early_exits" in name or "exit_embeddings" in name or "lte_" in name:
            continue
        if name.startswith("encoder.layer."):
            parts = name.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                layer_num = int(parts[2]) + 1
                if layer_num <= exit_layer:
                    total += p.numel()
        elif name.startswith("encoder."):
            if exit_layer >= 1:
                total += p.numel()
        else:
            total += p.numel()
    return max(1, total)


# Source: Subgraph weighting Eq. (2) in Hamed et al. (ICDAR 2024, arXiv:2405.12705) & params_per_exit/EETrainer in https://github.com/Jordy-VL/multi-modal-early-exit/blob/main/EE/models/EE_modules.py
def compute_exit_weights(
    model: nn.Module,
    exit_layers: Sequence[int],
    weighting_mode: str = "subgraph_paper",
    gamma: float = 0.5,
) -> Dict[int, float]:
    sorted_layers = sorted(int(l) for l in exit_layers)
    k = len(sorted_layers)
    if k == 0:
        return {}
    if k == 1 or weighting_mode == "uniform":
        return {l: 1.0 / k for l in sorted_layers}

    inv_counts = {l: 1.0 / float(_count_subgraph_params(model, l)) for l in sorted_layers}

    if weighting_mode == "subgraph_paper":
        early_layers = sorted_layers[:-1]
        final_layer = sorted_layers[-1]
        early_denom = sum(inv_counts[l] for l in early_layers) or 1.0
        weights: Dict[int, float] = {}
        for l in early_layers:
            w_sub = inv_counts[l] / early_denom
            weights[l] = gamma * w_sub if gamma != 0.0 else w_sub
        weights[final_layer] = (1.0 - gamma) if gamma != 0.0 else 1.0
        return weights

    if weighting_mode == "subgraph_repo":
        early_layers = sorted_layers[:-1]
        final_layer = sorted_layers[-1]
        early_denom = sum(inv_counts[l] for l in early_layers) or 1.0
        weights = {}
        num_early = len(early_layers)
        for l in early_layers:
            w_sub = inv_counts[l] / early_denom
            weights[l] = (gamma / float(num_early)) * w_sub if gamma != 0.0 else w_sub
        weights[final_layer] = (1.0 - gamma) if gamma != 0.0 else 1.0
        return weights

    raise ValueError(f"Unsupported weighting_mode: {weighting_mode}")


def _build_linear_warmup_scheduler(
    optimizer: Any,
    total_steps: int,
    warmup_ratio: float = 0.0,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = int(total_steps * warmup_ratio) if warmup_ratio > 0.0 and total_steps > 1 else 0

    def _lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        denom = float(max(1, total_steps - warmup_steps))
        return max(0.0, float(total_steps - current_step) / denom)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _build_cosine_warmup_scheduler(
    optimizer: Any,
    total_steps: int,
    warmup_ratio: float = 0.1,
    warmup_start_lr_ratio: float = 0.1,
    eta_min_ratio: float = 0.0,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = int(total_steps * warmup_ratio) if warmup_ratio > 0.0 and total_steps > 1 else 0

    def _lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            frac = float(current_step + 1) / float(warmup_steps)
            return warmup_start_lr_ratio + (1.0 - warmup_start_lr_ratio) * frac
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return eta_min_ratio + (1.0 - eta_min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _create_synthetic_batches(
    num_samples: int,
    batch_size: int,
    num_classes: int,
    is_contrastive: bool,
    seed: int = 42,
    seq_len: int = 32,
    n_views: int = 2,
) -> List[Dict[str, Any]]:
    gen = torch.Generator().manual_seed(seed)
    batches: List[Dict[str, Any]] = []
    num_batches = max(1, (num_samples + batch_size - 1) // batch_size)
    view_count = max(2, int(n_views))
    for b_idx in range(num_batches):
        cur_bs = min(batch_size, num_samples - b_idx * batch_size)
        if cur_bs < 2:
            cur_bs = batch_size
        labels = torch.tensor([(b_idx * batch_size + i) % num_classes for i in range(cur_bs)], dtype=torch.long)
        input_ids = torch.randint(0, 1000, (cur_bs, seq_len), generator=gen, dtype=torch.long)
        attention_mask = torch.ones((cur_bs, seq_len), dtype=torch.long)
        bbox = torch.zeros((cur_bs, seq_len, 4), dtype=torch.long)
        if is_contrastive:
            p_base = torch.randn((cur_bs, 3, 224, 224), generator=gen)
            views = []
            for v_idx in range(view_count):
                pix = p_base if v_idx == 0 else p_base + 0.1 * torch.randn((cur_bs, 3, 224, 224), generator=gen)
                views.append(
                    {
                        "input_ids": input_ids.clone() if v_idx > 0 else input_ids,
                        "attention_mask": attention_mask.clone() if v_idx > 0 else attention_mask,
                        "bbox": bbox.clone() if v_idx > 0 else bbox,
                        "pixel_values": pix,
                    }
                )
            batches.append(
                {
                    "views": views,
                    "view1": views[0],
                    "view2": views[1],
                    "labels": labels,
                }
            )
        else:
            p1 = torch.randn((cur_bs, 3, 224, 224), generator=gen)
            batches.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "bbox": bbox,
                    "pixel_values": p1,
                    "labels": labels,
                }
            )
    return batches


def _build_loaders(
    data_dir: Union[str, Path],
    batch_size: int,
    num_workers: int,
    is_contrastive: bool,
    max_samples: Optional[int],
    dry_run: bool,
    num_classes: int,
    seed: int,
    eval_batch_size: Optional[int] = None,
    sampler_type: str = "random",
    pk_p: int = 4,
    pk_k: int = 2,
    transform: Optional[Any] = None,
    n_views: int = 2,
    word_dropout_prob: float = 0.0,
    bbox_jitter: int = 0,
    dist_rank: int = 0,
    dist_world_size: int = 1,
) -> Tuple[Any, Any]:
    val_bs = eval_batch_size if eval_batch_size is not None else batch_size
    if dry_run:
        n_train = max(batch_size * 2, min(max_samples or 4, 8))
        n_val = max(val_bs, min(max_samples or 4, 4))
        train_loader = _create_synthetic_batches(
            num_samples=n_train,
            batch_size=batch_size,
            num_classes=num_classes,
            is_contrastive=is_contrastive,
            seed=seed,
            n_views=n_views,
        )
        val_loader = _create_synthetic_batches(
            num_samples=n_val,
            batch_size=val_bs,
            num_classes=num_classes,
            is_contrastive=is_contrastive,
            seed=seed + 100,
            n_views=n_views,
        )
        return train_loader, val_loader

    collator = MultimodalCollator(max_length=512)
    train_tf = transform if transform is not None else (get_transforms() if is_contrastive else None)
    val_tf = train_tf if is_contrastive else None
    train_ds = RVLCDIPCachedDataset(
        data_dir=data_dir,
        split="train",
        transform=train_tf,
        is_contrastive=is_contrastive,
        max_samples=max_samples,
        n_views=n_views,
        word_dropout_prob=word_dropout_prob if is_contrastive else 0.0,
        bbox_jitter=bbox_jitter if is_contrastive else 0,
    )
    val_ds = RVLCDIPCachedDataset(
        data_dir=data_dir,
        split="val",
        transform=val_tf,
        is_contrastive=is_contrastive,
        max_samples=max_samples,
        n_views=n_views,
    )
    pin = torch.cuda.is_available() and dist_world_size <= 1 and batch_size < 64
    worker_init = _SeededWorkerInit(seed + dist_rank * 100) if num_workers > 0 else None
    val_worker_init = _SeededWorkerInit(seed + 10000) if num_workers > 0 else None
    train_gen = torch.Generator().manual_seed(seed + dist_rank * 100)
    if sampler_type == "pk" and len(train_ds) > 0:
        train_labels = [int(r["label"]) for r in train_ds.records]
        batch_sampler: Any = PKBatchSampler(train_labels, p=pk_p, k=pk_k, seed=seed)
        if dist_world_size > 1:
            batch_sampler = _DistributedShardBatchSampler(batch_sampler, dist_rank, dist_world_size)
        train_loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            collate_fn=collator,
            pin_memory=pin,
            worker_init_fn=worker_init,
        )
    elif dist_world_size > 1 and not is_contrastive and len(train_ds) > 0:
        dist_sampler = DistributedSampler(
            train_ds,
            num_replicas=dist_world_size,
            rank=dist_rank,
            shuffle=True,
            seed=seed,
        )
        local_bs = max(1, batch_size // dist_world_size)
        train_loader = DataLoader(
            train_ds,
            batch_size=local_bs,
            sampler=dist_sampler,
            num_workers=num_workers,
            collate_fn=collator,
            pin_memory=pin,
            drop_last=False,
            worker_init_fn=worker_init,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=collator,
            pin_memory=pin,
            drop_last=is_contrastive and len(train_ds) >= batch_size,
            worker_init_fn=worker_init,
            generator=train_gen,
        )
    if is_contrastive and sampler_type == "pk" and len(val_ds) > 0:
        val_labels = [int(r["label"]) for r in val_ds.records]
        if pk_p * pk_k > 128:
            val_pk_p = min(pk_p, max(2, min(num_classes, 64)))
            val_pk_k = max(2, min(pk_k, 128 // max(1, val_pk_p)))
        else:
            val_pk_p = pk_p
            val_pk_k = pk_k
        val_pk: Any = PKBatchSampler(val_labels, p=val_pk_p, k=val_pk_k, seed=seed + 10000)
        if dist_world_size > 1:
            val_pk = _DistributedShardBatchSampler(val_pk, dist_rank, dist_world_size)
        val_loader = DataLoader(
            val_ds,
            batch_sampler=val_pk,
            num_workers=num_workers,
            collate_fn=collator,
            pin_memory=pin,
            worker_init_fn=val_worker_init,
        )
    else:
        val_loader = DataLoader(
            val_ds,
            batch_size=val_bs,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collator,
            pin_memory=pin,
            drop_last=False,
            worker_init_fn=val_worker_init,
        )
    return train_loader, val_loader


def _move_view(view: Dict[str, Any], device: torch.device) -> Dict[str, torch.Tensor]:
    out = {
        "input_ids": view["input_ids"].to(device, non_blocking=True),
        "bbox": view["bbox"].to(device, non_blocking=True),
        "pixel_values": view["pixel_values"].to(device, non_blocking=True),
    }
    if view.get("attention_mask") is not None:
        out["attention_mask"] = view["attention_mask"].to(device, non_blocking=True)
    return out


def _extract_batch_views(batch: Dict[str, Any]) -> List[Dict[str, Any]]:
    if "views" in batch and batch["views"]:
        return list(batch["views"])
    return [batch["view1"], batch["view2"]]


def _slice_move_view(
    view: Dict[str, Any],
    start: int,
    end: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    out: Dict[str, Any] = {
        "input_ids": view["input_ids"][start:end],
        "bbox": view["bbox"][start:end],
        "pixel_values": view["pixel_values"][start:end],
    }
    if view.get("attention_mask") is not None:
        out["attention_mask"] = view["attention_mask"][start:end]
    return _move_view(out, device)


def _select_move_view(
    view: Dict[str, Any],
    indices: Sequence[int],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    idx_t = torch.as_tensor(list(indices), dtype=torch.long)
    out: Dict[str, Any] = {
        "input_ids": view["input_ids"][idx_t],
        "bbox": view["bbox"][idx_t],
        "pixel_values": view["pixel_values"][idx_t],
    }
    if view.get("attention_mask") is not None:
        out["attention_mask"] = view["attention_mask"][idx_t]
    return _move_view(out, device)


def _evaluate_ee_model(
    model: LayoutLMv3EEForSequenceClassification,
    val_loader: Any,
    exit_layers: Sequence[int],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, Any]:
    model.eval()
    logits_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in exit_layers}
    labels_buf: List[torch.Tensor] = []

    with torch.no_grad():
        for batch in val_loader:
            labels = batch["labels"].to(device, non_blocking=True)
            inputs = _move_view(batch, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
                outputs = model(**inputs)
            for idx, l in enumerate(exit_layers[:-1]):
                st = outputs.exit_states[idx]
                lg = st[0] if isinstance(st, tuple) else st
                logits_buf[l].append(lg.detach().float().cpu())
            logits_buf[exit_layers[-1]].append(outputs.logits.detach().float().cpu())
            labels_buf.append(labels.detach().cpu())

    all_labels = torch.cat(labels_buf, dim=0).numpy()
    per_exit_acc: Dict[str, float] = {}
    per_exit_ece: Dict[str, float] = {}
    for l in exit_layers:
        all_logits = torch.cat(logits_buf[l], dim=0).numpy()
        preds = np.argmax(all_logits, axis=-1)
        per_exit_acc[str(l)] = float(np.mean(preds == all_labels) * 100.0)
        per_exit_ece[str(l)] = float(compute_ece(all_labels, all_logits))

    model.train()
    return {"accuracy": per_exit_acc, "ece": per_exit_ece}


def _evaluate_dic_model(
    model: DICWithoutGroupwise,
    val_loader: Any,
    exit_layers: Sequence[int],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, Any]:
    model.eval()
    logits_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in exit_layers}
    labels_buf: List[torch.Tensor] = []

    with torch.no_grad():
        for batch in val_loader:
            labels = batch["labels"].to(device, non_blocking=True)
            inputs = _move_view(batch, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
                out = model(**inputs, compute_projections=False, compute_logits=True)
            for l in exit_layers:
                logits_buf[l].append(out.logits_dict[l].detach().float().cpu())
            labels_buf.append(labels.detach().cpu())

    all_labels = torch.cat(labels_buf, dim=0).numpy()
    per_exit_acc: Dict[str, float] = {}
    per_exit_ece: Dict[str, float] = {}
    sorted_exits = sorted(int(l) for l in exit_layers)
    cal_logits_list: List[np.ndarray] = []
    cal_accs: List[float] = []
    cal_eces: List[float] = []
    for l in sorted_exits:
        all_logits = torch.cat(logits_buf[l], dim=0).numpy()
        preds = np.argmax(all_logits, axis=-1)
        per_exit_acc[str(l)] = float(np.mean(preds == all_labels) * 100.0)
        per_exit_ece[str(l)] = float(compute_ece(all_labels, all_logits))

        scaler = TemperatureScaler()
        scaler.fit(all_labels, all_logits)
        logits_cal = scaler.temperature_scale(all_logits)
        cal_preds = np.argmax(logits_cal, axis=-1)
        cal_accs.append(float(np.mean(cal_preds == all_labels)))
        cal_eces.append(float(compute_ece(all_labels, logits_cal)))
        cal_logits_list.append(logits_cal)

    mean_acc = float(np.mean(list(per_exit_acc.values()))) if per_exit_acc else 0.0
    heur_acc = mean_acc
    heur_avg_layer = float(sorted_exits[-1]) if sorted_exits else 12.0
    if cal_logits_list and all_labels.size > 0:
        policy = EarlyExitPolicy(np.stack(cal_logits_list, axis=0), device="cpu")
        exits_store, heur_logits, _, _ = policy.accuracy_calibration_heuristic(
            accuracies=cal_accs,
            eces=cal_eces,
            epsilon=0.1,
        )
        heur_preds = np.argmax(heur_logits.numpy(), axis=-1)
        heur_acc = float(np.mean(heur_preds == all_labels) * 100.0)
        heur_avg_layer = float(np.mean([sorted_exits[int(idx)] for idx in exits_store]))

    model.train()
    if model.is_encoder_frozen:
        model.backbone.eval()
    return {
        "accuracy": per_exit_acc,
        "ece": per_exit_ece,
        "mean_accuracy": mean_acc,
        "heuristic_accuracy": heur_acc,
        "heuristic_avg_exit": heur_avg_layer,
    }


def _format_eta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m}m{s:02d}s"


def _set_pk_sampler_epoch(loader: Any, epoch_zero_based: int) -> None:
    bs = getattr(loader, "batch_sampler", None)
    if bs is not None and hasattr(bs, "set_epoch"):
        bs.set_epoch(epoch_zero_based)


def _evaluate_dic_supcon_loss(
    model: nn.Module,
    val_loader: Any,
    supcon_criterion: MultiExitSupConLoss,
    exit_weights: Dict[int, float],
    exit_layers: Sequence[int],
    num_classes: int,
    smoothing_coeff: float,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    eval_seed: int,
    micro_batch_size: int = 0,
    is_dist: bool = False,
    dist_rank: int = 0,
    dist_world_size: int = 1,
    sharded_val: bool = False,
) -> Dict[str, Any]:
    saved_rng = _capture_rng_state()
    was_training = model.training
    model.eval()
    set_seed(eval_seed + (dist_rank if is_dist else 0))
    _set_pk_sampler_epoch(val_loader, 0)

    total_loss = 0.0
    per_exit = {l: 0.0 for l in exit_layers}
    n_batches = 0
    try:
        with torch.no_grad():
            for batch in val_loader:
                n_batches += 1
                labels = batch["labels"].to(device, non_blocking=True)
                views_raw = _extract_batch_views(batch)
                if is_dist and not sharded_val:
                    local_idx = list(range(dist_rank, int(labels.size(0)), dist_world_size))
                    views_raw, labels = _slice_raw_views_and_labels(views_raw, labels, local_idx)
                soft_targets = get_smooth_labels(
                    labels,
                    classid_list=num_classes,
                    smoothing_coeff=smoothing_coeff,
                ).to(device)
                bsz = int(labels.size(0))
                chunk_bs = micro_batch_size if (micro_batch_size > 0 and bsz > micro_batch_size) else (16 if bsz > 32 else bsz)

                per_view_proj_f32: List[Dict[int, torch.Tensor]] = []
                for v_raw in views_raw:
                    if chunk_bs >= bsz:
                        v_dev = _move_view(v_raw, device)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
                            vo = model(**v_dev, compute_projections=True, compute_logits=False)
                        per_view_proj_f32.append({l: t.float() for l, t in vo.projections_dict.items()})
                        del v_dev, vo
                    else:
                        chunks_by_layer: Dict[int, List[torch.Tensor]] = {l: [] for l in exit_layers}
                        for s in range(0, bsz, chunk_bs):
                            e = min(bsz, s + chunk_bs)
                            v_sub = _slice_move_view(v_raw, s, e, device)
                            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
                                vo = model(**v_sub, compute_projections=True, compute_logits=False)
                            for l in exit_layers:
                                chunks_by_layer[l].append(vo.projections_dict[l].float())
                            del v_sub, vo
                        per_view_proj_f32.append({l: torch.cat(chunks_by_layer[l], dim=0) for l in exit_layers})

                if is_dist:
                    counts = _dist_gather_counts(bsz, device, dist_world_size)
                    soft_targets = _dist_all_gather_varlen(soft_targets, device, counts)
                    per_view_proj_f32 = [
                        {
                            l: _dist_all_gather_varlen(vd[l], device, counts)
                            for l in exit_layers
                        }
                        for vd in per_view_proj_f32
                    ]

                l_dict = supcon_criterion(tuple(per_view_proj_f32), soft_targets)
                step_total = 0.0
                for l in exit_layers:
                    lv = float(l_dict[l].detach().item())
                    per_exit[l] += lv
                    step_total += float(exit_weights[l]) * lv
                total_loss += step_total
                del per_view_proj_f32, l_dict
    finally:
        model.train(was_training)
        _restore_rng_state(saved_rng)

    return {
        "total_loss": total_loss / max(1, n_batches),
        "exit_losses": {str(l): per_exit[l] / max(1, n_batches) for l in exit_layers},
    }


# Source: Baseline EE training (one_stage_subgraphs_weighted, AdamW, max_confidence) from https://github.com/Jordy-VL/multi-modal-early-exit/blob/main/EE/configs.py & https://github.com/Jordy-VL/multi-modal-early-exit/blob/main/EE/IC_only.py
def run_exp1_hamed_ce(
    data_dir: Union[str, Path],
    output_dir: Union[str, Path],
    exit_layers: Sequence[int] = (0, 1, 4, 8, 10, 12),
    num_classes: int = 16,
    weighting_mode: str = "subgraph_repo",
    gamma: float = 0.5,
    batch_size: int = 2,
    eval_batch_size: int = 1,
    grad_accum_steps: int = 1,
    epochs: int = 20,
    lr: float = 1e-4,
    weight_decay: float = 0.0,
    warmup_ratio: float = 0.0,
    scheduler_type: str = "linear",
    max_grad_norm: float = 1.0,
    probe_every_n_steps: int = 10,
    landscape_grid_size: int = 11,
    landscape_span: float = 0.5,
    max_samples: Optional[int] = None,
    num_workers: int = 0,
    seed: int = 42,
    device: str = "cuda",
    use_amp: bool = True,
    use_checkpointing: bool = True,
    dry_run: bool = False,
    resume: bool = True,
) -> Dict[str, Any]:
    set_seed(seed)
    dev = _resolve_device(device)
    amp_dt = _amp_dtype(dev)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    log_file = out_path / "gradient_conflict_log.json"
    final_ckpt = out_path / "model_final.pt"
    last_ckpt = out_path / "checkpoint_last.pt"
    if resume and log_file.exists() and final_ckpt.exists():
        print(f"[Exp1 Hamed CE] Already completed at {out_path}, loading saved log.")
        return json.loads(log_file.read_text(encoding="utf-8"))

    sorted_exits = sorted({int(l) for l in exit_layers})
    if not sorted_exits or any(l < 0 or l > 12 for l in sorted_exits):
        raise ValueError(f"exit_layers must be integers in [0, 12], got {exit_layers}")
    if sorted_exits[-1] != 12:
        raise ValueError(
            f"LayoutLMv3EEForSequenceClassification requires final exit layer 12, got {sorted_exits}"
        )
    early_ee_spec: List[Union[str, int]] = [
        "text_visual_concat" if l == 0 else l for l in sorted_exits[:-1]
    ]
    ee_cfg = ExitConfig(
        training_strategy="one_stage_subgraphs_weighted",
        inference_strategy="max_confidence",
        exits=early_ee_spec,
        encoder_layer_strategy="ramp",
        exit_head_num_layers=2,
        gamma=gamma,
    )
    model = LayoutLMv3EEForSequenceClassification.from_local_checkpoint(
        num_labels=num_classes,
        ee_config=ee_cfg,
    ).to(dev)

    if use_checkpointing:
        enable_layoutlmv3_checkpointing(model)

    exit_weights = compute_exit_weights(
        model=model,
        exit_layers=sorted_exits,
        weighting_mode=weighting_mode,
        gamma=gamma,
    )

    probe_layers = tuple(sorted_exits[:-1])
    probe_groups = extract_shared_layer_param_groups(model, probe_layers=probe_layers)
    prober = GradientConflictProber(probe_param_groups=probe_groups)

    train_loader, val_loader = _build_loaders(
        data_dir=data_dir,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        num_workers=num_workers,
        is_contrastive=False,
        max_samples=max_samples,
        dry_run=dry_run,
        num_classes=num_classes,
        seed=seed,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dev.type == "cuda" and amp_dt == torch.float16)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, grad_accum_steps)))
    total_steps = steps_per_epoch * epochs
    if scheduler_type == "linear":
        scheduler = _build_linear_warmup_scheduler(optimizer, total_steps=total_steps, warmup_ratio=warmup_ratio)
    elif scheduler_type in ("cosine", "warmup_cosine"):
        scheduler = _build_cosine_warmup_scheduler(optimizer, total_steps=total_steps, warmup_ratio=warmup_ratio)
    else:
        raise ValueError(f"Unsupported scheduler_type: {scheduler_type}")

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    epoch_logs: List[Dict[str, Any]] = []
    global_step = 0
    start_epoch = 1
    best_val_acc = -1.0
    elapsed_prior = 0.0
    if resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        if "scaler_state_dict" in ck and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler_state_dict"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        global_step = int(ck.get("global_step", 0))
        epoch_logs = list(ck.get("epoch_logs", []))
        prober.history = list(ck.get("step_logs", []))
        best_val_acc = float(ck.get("best_val_acc", -1.0))
        elapsed_prior = float(ck.get("elapsed_sec", 0.0))
        _restore_rng_state(ck.get("rng_state"))
        print(f"[Exp1 Hamed CE] Resumed from {last_ckpt} at epoch {start_epoch}/{epochs}", flush=True)

    model.train()

    for epoch in range(start_epoch, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        running_total = 0.0
        running_per_exit = {l: 0.0 for l in sorted_exits}
        n_batches = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            global_step += 1
            n_batches += 1
            labels = batch["labels"].to(dev, non_blocking=True)
            inputs = _move_view(batch, dev)

            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                outputs = model(**inputs, labels=labels)
                layer_losses: Dict[int, torch.Tensor] = {}
                for i, l in enumerate(sorted_exits[:-1]):
                    layer_losses[l] = outputs.exit_losses[i]
                layer_losses[sorted_exits[-1]] = outputs.loss

                total_loss = torch.zeros((), device=dev, dtype=outputs.loss.dtype)
                for l, lv in layer_losses.items():
                    total_loss = total_loss + exit_weights[l] * lv

            if global_step == 1 or (probe_every_n_steps > 0 and global_step % probe_every_n_steps == 0):
                prober.probe(step=global_step, exit_losses=layer_losses, weights=exit_weights)

            scaler.scale(total_loss / float(max(1, grad_accum_steps))).backward()
            running_total += float(total_loss.detach().float().item())
            for l, lv in layer_losses.items():
                running_per_exit[l] += float(lv.detach().float().item())

            if step_idx % max(1, grad_accum_steps) == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_metrics = _evaluate_ee_model(model, val_loader, sorted_exits, dev, use_amp, amp_dt)
        epoch_rec = {
            "epoch": epoch,
            "train_total_loss": running_total / max(1, n_batches),
            "train_exit_losses": {str(l): running_per_exit[l] / max(1, n_batches) for l in sorted_exits},
            "val_accuracy": val_metrics["accuracy"],
            "val_ece": val_metrics["ece"],
            "lr": float(scheduler.get_last_lr()[0]),
        }
        epoch_logs.append(epoch_rec)
        val_l12 = float(val_metrics["accuracy"][str(sorted_exits[-1])])
        if val_l12 >= best_val_acc:
            best_val_acc = val_l12
            _save_checkpoint_atomic(model.state_dict(), out_path / "model_best.pt")
        _save_checkpoint_atomic(
            {
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "epoch_logs": epoch_logs,
                "step_logs": prober.history,
                "best_val_acc": best_val_acc,
                "elapsed_sec": elapsed_prior + float(time.perf_counter() - t0),
                "rng_state": _capture_rng_state(),
            },
            last_ckpt,
        )
        print(
            f"[Exp1 Hamed CE | {weighting_mode}] Epoch {epoch}/{epochs} "
            f"loss={epoch_rec['train_total_loss']:.4f} "
            f"L{sorted_exits[0]}={val_metrics['accuracy'][str(sorted_exits[0])]:.2f}% "
            f"L{sorted_exits[-1]}={val_l12:.2f}%",
            flush=True,
        )

    del optimizer, scheduler, scaler
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    probe_batches = list(itertools.islice(val_loader, 2))

    def _eval_landscape_losses() -> Dict[int, torch.Tensor]:
        acc_losses: Dict[int, List[torch.Tensor]] = {l: [] for l in sorted_exits}
        for b in probe_batches:
            labels = b["labels"].to(dev, non_blocking=True)
            inputs = _move_view(b, dev)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                outputs = model(**inputs, labels=labels)
            for i, l in enumerate(sorted_exits[:-1]):
                acc_losses[l].append(outputs.exit_losses[i])
            acc_losses[sorted_exits[-1]].append(outputs.loss)
        return {l: torch.stack(acc_losses[l]).mean() for l in sorted_exits}

    landscape = compute_2d_loss_landscape(
        model=model,
        eval_losses_fn=_eval_landscape_losses,
        shallow_key=sorted_exits[0],
        deep_key=sorted_exits[-1],
        weights=exit_weights,
        grid_size=landscape_grid_size,
        span=landscape_span,
        seed=seed,
    )

    wall_time = elapsed_prior + float(time.perf_counter() - t0)
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
        if dev.type == "cuda"
        else 0.0
    )

    payload: Dict[str, Any] = {
        "experiment": "exp1_hamed_ce",
        "config": {
            "exit_layers": sorted_exits,
            "weighting_mode": weighting_mode,
            "exit_weights": {str(k): v for k, v in exit_weights.items()},
            "gamma": gamma,
            "batch_size": batch_size,
            "eval_batch_size": eval_batch_size,
            "grad_accum_steps": grad_accum_steps,
            "epochs": epochs,
            "lr": lr,
            "weight_decay": weight_decay,
            "warmup_ratio": warmup_ratio,
            "scheduler_type": scheduler_type,
            "max_grad_norm": max_grad_norm,
            "seed": seed,
            "dry_run": dry_run,
        },
        "epoch_logs": epoch_logs,
        "step_logs": prober.history,
        "summary": prober.summarize(),
        "loss_landscape": landscape,
        "runtime_sec": wall_time,
        "peak_vram_mb": peak_vram_mb,
    }

    log_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _save_checkpoint_atomic(model.state_dict(), final_ckpt)
    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def _run_exp2_gradcache_step(
    model: DICWithoutGroupwise,
    views_raw: Sequence[Dict[str, Any]],
    sorted_exits: List[int],
    exit_weights: Dict[int, float],
    stage1_params: List[nn.Parameter],
    optimizer: Any,
    scaler: torch.amp.GradScaler,
    scheduler: Any,
    supcon_criterion: MultiExitSupConLoss,
    soft_targets: torch.Tensor,
    grad_accum_steps: int,
    do_step: bool,
    max_grad_norm: float,
    micro_bs: int,
    use_amp: bool,
    amp_dt: torch.dtype,
    dev: torch.device,
    is_dist: bool = False,
    dist_rank: int = 0,
    dist_world_size: int = 1,
) -> Tuple[float, Dict[int, float]]:
    bsz = int(soft_targets.size(0))
    n_views = len(views_raw)
    eff_mb = max(1, min(bsz, int(micro_bs))) if bsz > 0 else 1
    chunks: List[Tuple[int, int]] = [(s, min(bsz, s + eff_mb)) for s in range(0, bsz, eff_mb)]
    rng_states: List[List[Tuple[torch.Tensor, Optional[torch.Tensor]]]] = []
    per_exit_views: Dict[int, List[torch.Tensor]] = {l: [] for l in sorted_exits}
    with torch.no_grad():
        for v_idx in range(n_views):
            v_rngs: List[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []
            v_projs: Dict[int, List[torch.Tensor]] = {l: [] for l in sorted_exits}
            for s, e in chunks:
                mv = _slice_move_view(views_raw[v_idx], s, e, dev)
                v_rngs.append(_capture_micro_rng(dev))
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                    out = model(**mv, compute_projections=True, compute_logits=False)
                for l in sorted_exits:
                    v_projs[l].append(out.projections_dict[l].float())
                del mv, out
            rng_states.append(v_rngs)
            for l in sorted_exits:
                per_exit_views[l].append(torch.cat(v_projs[l], dim=0))
    if is_dist:
        counts = _dist_gather_counts(bsz, dev, dist_world_size)
        global_soft = _dist_all_gather_varlen(soft_targets, dev, counts)
        offset = sum(counts[:dist_rank])
    else:
        counts = [bsz]
        global_soft = soft_targets
        offset = 0
    proj_full: Dict[int, torch.Tensor] = {}
    for l in sorted_exits:
        local_p = torch.stack(per_exit_views[l], dim=1)
        global_p = _dist_all_gather_varlen(local_p, dev, counts) if is_dist else local_p
        proj_full[l] = global_p.detach().requires_grad_(True)
        del local_p, global_p
    del per_exit_views
    layer_losses: Dict[int, torch.Tensor] = {
        l: supcon_criterion.supcon(proj_full[l], global_soft) for l in sorted_exits
    }
    first_loss = next(iter(layer_losses.values()))
    total_loss = torch.zeros((), device=dev, dtype=first_loss.dtype)
    for l, lv in layer_losses.items():
        total_loss = total_loss + exit_weights[l] * lv
    total_val = float(total_loss.detach().float().item())
    per_exit_vals = {l: float(lv.detach().float().item()) for l, lv in layer_losses.items()}
    (total_loss / float(max(1, grad_accum_steps))).backward()
    z_grads: Dict[int, torch.Tensor] = {
        l: proj_full[l].grad[offset : offset + bsz].detach() for l in sorted_exits
    }
    del layer_losses, total_loss, proj_full, global_soft
    for v_idx in range(n_views):
        for c_idx, (s, e) in enumerate(chunks):
            mv = _slice_move_view(views_raw[v_idx], s, e, dev)
            _restore_micro_rng(rng_states[v_idx][c_idx], dev)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                out = model(**mv, compute_projections=True, compute_logits=False)
            proxy_loss = torch.zeros((), device=dev, dtype=torch.float32)
            for l in sorted_exits:
                proxy_loss = proxy_loss + (out.projections_dict[l].float() * z_grads[l][s:e, v_idx]).sum()
            scaler.scale(proxy_loss).backward()
            del mv, out, proxy_loss
    del z_grads, rng_states
    if do_step:
        if is_dist:
            for p in stage1_params:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        scaler.unscale_(optimizer)
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(stage1_params, max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
    return total_val, per_exit_vals


# Source: Stage 1 (SimCLR arXiv:2002.05709 + ConOSR AAAI 2023 SupCon-ST without Mixup) & Stage 2 (ConOSR Step 2 Classifier + SimCLR Linear Eval)
def run_exp2_supcon(
    data_dir: Union[str, Path],
    output_dir: Union[str, Path],
    exit_layers: Sequence[int] = (0, 1, 4, 8, 10, 12),
    num_classes: int = 16,
    weighting_mode: str = "uniform",
    gamma: float = 0.5,
    batch_size: int = 4,
    grad_accum_steps: int = 4,
    sampler: str = "pk",
    pk_p: int = 2,
    pk_k: int = 2,
    epochs: int = 30,
    lr: float = 5e-5,
    weight_decay: float = 1e-4,
    exclude_bias_norm: bool = True,
    warmup_ratio: float = 0.1,
    warmup_start_lr_ratio: float = 0.1,
    eta_min_ratio: float = 0.0,
    temperature: float = 0.1,
    base_temperature: Optional[float] = None,
    smoothing_coeff: float = 0.1,
    use_lars: bool = False,
    lars_eta: float = 0.02,
    max_grad_norm: float = 1.0,
    max_shear: float = 4.0,
    brightness_range: Tuple[float, float] = (0.8, 1.2),
    p_blur: float = 0.5,
    blur_sigma: Tuple[float, float] = (0.1, 2.0),
    noise_std: float = 8.0,
    p_erase: float = 0.3,
    epochs_stage2: int = 20,
    batch_size_stage2: Optional[int] = None,
    eval_batch_size: int = 1,
    grad_accum_steps_stage2: int = 1,
    lr_stage2: float = 3e-4,
    weight_decay_stage2: float = 0.0,
    label_smoothing_stage2: float = 0.1,
    use_aug_stage2: bool = True,
    probe_every_n_steps: int = 10,
    landscape_grid_size: int = 11,
    landscape_span: float = 0.5,
    max_samples: Optional[int] = None,
    num_workers: int = 0,
    seed: int = 42,
    device: str = "cuda",
    use_amp: bool = True,
    use_checkpointing: bool = True,
    dry_run: bool = False,
    run_stage2_probe: bool = True,
    resume: bool = True,
    stage1_ckpt_for_stage2: str = "best",
    n_views: int = 2,
    micro_batch_size: int = 0,
    max_run_hours: Optional[float] = None,
) -> Dict[str, Any]:
    out_path = Path(output_dir)
    log_file = out_path / "gradient_conflict_log.json"
    final_ckpt = out_path / "model_final.pt"
    s1_ckpt = out_path / "checkpoint_stage1_last.pt"
    s1_best_ckpt = out_path / "stage1_best.pt"
    s1_final_ckpt = out_path / "stage1_final.pt"
    s2_ckpt = out_path / "checkpoint_stage2_last.pt"
    want_stage2 = bool(run_stage2_probe and epochs_stage2 > 0)
    if resume and log_file.exists() and final_ckpt.exists():
        saved_log = json.loads(log_file.read_text(encoding="utf-8"))
        done_s1 = len(saved_log.get("epoch_logs", [])) >= epochs
        done_s2 = (not want_stage2) or (len(saved_log.get("stage2_logs", [])) >= epochs_stage2)
        if done_s1 and done_s2:
            if int(os.environ.get("RANK", "0")) == 0:
                print(f"[Exp2 SupCon] Already completed at {out_path}, loading saved log.", flush=True)
            return saved_log

    is_dist, dist_rank, _, dist_world_size, dev, we_init_dist = _init_exp3_distributed(device)
    is_main = dist_rank == 0
    try:
        set_seed(seed)
        amp_dt = _amp_dtype(dev)
        if is_main:
            out_path.mkdir(parents=True, exist_ok=True)
        if is_dist:
            dist.barrier()

        sorted_exits = sorted({int(l) for l in exit_layers})
        if not sorted_exits or any(l < 0 or l > 12 for l in sorted_exits):
            raise ValueError(f"exit_layers must be integers in [0, 12], got {exit_layers}")
        model = DICWithoutGroupwise(
            num_classes=num_classes,
            exit_layers=sorted_exits,
            projection_dim=128,
        ).to(dev)

        if use_checkpointing:
            enable_layoutlmv3_checkpointing(model)
        if is_dist:
            for t in list(model.parameters()) + list(model.buffers()):
                dist.broadcast(t.data, src=0)

        exit_weights = compute_exit_weights(
            model=model,
            exit_layers=sorted_exits,
            weighting_mode=weighting_mode,
            gamma=gamma,
        )

        probe_layers = tuple(sorted_exits[:-1])
        probe_groups = extract_shared_layer_param_groups(model, probe_layers=probe_layers)
        prober = GradientConflictProber(probe_param_groups=probe_groups)

        resolved_base_temp = temperature if base_temperature is None else base_temperature
        supcon_criterion = MultiExitSupConLoss(
            exit_layers=sorted_exits,
            temperature=temperature,
            base_temperature=resolved_base_temp,
        ).to(dev)
        ce_criterion = MultiExitCELoss(
            exit_layers=sorted_exits,
            label_smoothing=label_smoothing_stage2,
        ).to(dev)

        aug_tf = get_transforms(
            max_shear=max_shear,
            brightness_range=brightness_range,
            p_erase=p_erase,
            noise_std=noise_std,
            p_blur=p_blur,
            blur_sigma=blur_sigma,
        )

        train_loader_s1, val_loader_s1 = _build_loaders(
            data_dir=data_dir,
            batch_size=batch_size,
            eval_batch_size=batch_size,
            num_workers=num_workers,
            is_contrastive=True,
            max_samples=max_samples,
            dry_run=dry_run,
            num_classes=num_classes,
            seed=seed,
            sampler_type=sampler,
            pk_p=pk_p,
            pk_k=pk_k,
            transform=aug_tf,
            n_views=n_views,
            dist_rank=dist_rank,
            dist_world_size=dist_world_size,
        )

        stage1_named_params = [
            (f"backbone.{n}", p) for n, p in model.backbone.named_parameters()
        ] + [
            (f"projection_heads.{n}", p) for n, p in model.projection_heads.named_parameters()
        ]
        stage1_params = [p for _, p in stage1_named_params]
        stage1_param_groups = build_adamw_param_groups(
            stage1_named_params,
            weight_decay=weight_decay,
            exclude_bias_norm=exclude_bias_norm,
        )
        base_opt = torch.optim.AdamW(stage1_param_groups, lr=lr)
        optimizer = LARSWrapper(base_opt, eta=lars_eta, clip=True) if use_lars else base_opt
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dev.type == "cuda" and amp_dt == torch.float16)
        steps_per_epoch = max(1, math.ceil(len(train_loader_s1) / max(1, grad_accum_steps)))
        scheduler = _build_cosine_warmup_scheduler(
            base_opt,
            total_steps=steps_per_epoch * epochs,
            warmup_ratio=warmup_ratio,
            warmup_start_lr_ratio=warmup_start_lr_ratio,
            eta_min_ratio=eta_min_ratio,
        )

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        t0 = time.perf_counter()
        epoch_logs: List[Dict[str, Any]] = []
        stage2_logs: List[Dict[str, Any]] = []
        global_step = 0
        start_epoch = 1
        stage1_done = False
        landscape: Optional[Dict[str, Any]] = None
        elapsed_prior = 0.0
        best_s1_val_loss = float("inf")
        max_run_sec = float(max_run_hours) * 3600.0 if (max_run_hours is not None and float(max_run_hours) > 0) else None
        bs2 = batch_size_stage2 if batch_size_stage2 is not None else batch_size

        def _build_exp2_payload(paused_early: bool = False, paused_stage: Optional[int] = None) -> Dict[str, Any]:
            wall_time = elapsed_prior + float(time.perf_counter() - t0)
            peak_vram_mb = (
                float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
                if dev.type == "cuda"
                else 0.0
            )
            return {
                "experiment": "exp2_supcon",
                "completed": not paused_early,
                "paused_early": paused_early,
                "paused_stage": paused_stage,
                "config": {
                    "exit_layers": sorted_exits,
                    "weighting_mode": weighting_mode,
                    "exit_weights": {str(k): v for k, v in exit_weights.items()},
                    "gamma": gamma,
                    "batch_size": batch_size,
                    "grad_accum_steps": grad_accum_steps,
                    "n_views": n_views,
                    "micro_batch_size": micro_batch_size,
                    "max_run_hours": max_run_hours,
                    "sampler": sampler,
                    "pk_p": pk_p,
                    "pk_k": pk_k,
                    "epochs": epochs,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "exclude_bias_norm": exclude_bias_norm,
                    "warmup_ratio": warmup_ratio,
                    "temperature": temperature,
                    "base_temperature": resolved_base_temp,
                    "smoothing_coeff": smoothing_coeff,
                    "use_lars": use_lars,
                    "lars_eta": lars_eta,
                    "epochs_stage2": epochs_stage2,
                    "batch_size_stage2": bs2,
                    "eval_batch_size": eval_batch_size,
                    "grad_accum_steps_stage2": grad_accum_steps_stage2,
                    "lr_stage2": lr_stage2,
                    "weight_decay_stage2": weight_decay_stage2,
                    "label_smoothing_stage2": label_smoothing_stage2,
                    "use_aug_stage2": use_aug_stage2,
                    "seed": seed,
                    "dry_run": dry_run,
                },
                "epoch_logs": epoch_logs,
                "stage2_logs": stage2_logs,
                "step_logs": prober.history,
                "summary": prober.summarize(),
                "loss_landscape": landscape,
                "runtime_sec": wall_time,
                "peak_vram_mb": peak_vram_mb,
            }

        if resume and s1_ckpt.exists():
            ck1 = torch.load(s1_ckpt, map_location=dev, weights_only=False)
            model.load_state_dict(ck1["model_state_dict"])
            if ck1.get("optimizer_state_dict"):
                base_opt.load_state_dict(ck1["optimizer_state_dict"])
            if ck1.get("scheduler_state_dict"):
                scheduler.load_state_dict(ck1["scheduler_state_dict"])
            if ck1.get("scaler_state_dict") and scaler.is_enabled():
                scaler.load_state_dict(ck1["scaler_state_dict"])
            start_epoch = int(ck1.get("epoch", 0)) + 1
            global_step = int(ck1.get("global_step", 0))
            best_s1_val_loss = float(ck1.get("best_s1_val_loss", float("inf")))
            epoch_logs = list(ck1.get("epoch_logs", []))
            prober.history = list(ck1.get("step_logs", []))
            stage1_done = bool(ck1.get("stage1_done", False))
            landscape = ck1.get("landscape")
            elapsed_prior = float(ck1.get("elapsed_sec", 0.0))
            _restore_rng_state(ck1.get("rng_state"))
            if is_main:
                print(
                    f"[Exp2 SupCon Stage1] Resumed from {s1_ckpt} (start_epoch={start_epoch}/{epochs}, stage1_done={stage1_done})",
                    flush=True,
                )
        elif is_dist and dist_rank > 0:
            set_seed(seed + dist_rank * 1000)

        model.unfreeze_encoder()
        model.train()
        total_s1_batches = len(train_loader_s1)
        log_interval = max(1, min(5, total_s1_batches))

        for epoch in range(start_epoch, epochs + 1):
            _set_pk_sampler_epoch(train_loader_s1, epoch - 1)
            ep_t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            running_total = 0.0
            running_per_exit = {l: 0.0 for l in sorted_exits}
            n_batches = 0

            for step_idx, batch in enumerate(train_loader_s1, start=1):
                global_step += 1
                n_batches += 1
                labels = batch["labels"].to(dev, non_blocking=True)
                views_raw = _extract_batch_views(batch)
                if is_dist and (dry_run or sampler != "pk"):
                    local_idx = list(range(dist_rank, int(labels.size(0)), dist_world_size))
                    views_raw, labels = _slice_raw_views_and_labels(views_raw, labels, local_idx)
                soft_targets = get_smooth_labels(
                    labels,
                    classid_list=num_classes,
                    smoothing_coeff=smoothing_coeff,
                ).to(dev)
                bsz = int(labels.size(0))
                eff_micro_bs = (
                    int(micro_batch_size)
                    if micro_batch_size > 0
                    else (8 if (bsz > 32 or len(views_raw) > 2) else (bsz if is_dist else 0))
                )

                if probe_every_n_steps > 0 and is_main and (global_step == 1 or global_step % probe_every_n_steps == 0):
                    probe_cap = min(bsz, max(2, eff_micro_bs) if eff_micro_bs > 0 else 16, 16)
                    if probe_cap < bsz:
                        stride = max(1, bsz // probe_cap)
                        probe_idx = list(range(0, bsz, stride))[:probe_cap]
                        pv1 = _select_move_view(views_raw[0], probe_idx, dev)
                        pv2 = _select_move_view(views_raw[1], probe_idx, dev)
                        probe_soft = soft_targets[probe_idx]
                    else:
                        pv1 = _move_view(views_raw[0], dev)
                        pv2 = _move_view(views_raw[1], dev)
                        probe_soft = soft_targets
                    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                        po1 = model(**pv1, compute_projections=True, compute_logits=False)
                        po2 = model(**pv2, compute_projections=True, compute_logits=False)
                    p1_f32 = {l: t.float() for l, t in po1.projections_dict.items()}
                    p2_f32 = {l: t.float() for l, t in po2.projections_dict.items()}
                    probe_losses = supcon_criterion((p1_f32, p2_f32), probe_soft)
                    prober.probe(step=global_step, exit_losses=probe_losses, weights=exit_weights)
                    del pv1, pv2, po1, po2, probe_losses

                do_step = (step_idx % max(1, grad_accum_steps) == 0) or (step_idx == total_s1_batches)
                step_total, step_per_exit = _run_exp2_gradcache_step(
                    model=model,
                    views_raw=views_raw,
                    sorted_exits=sorted_exits,
                    exit_weights=exit_weights,
                    stage1_params=stage1_params,
                    optimizer=optimizer,
                    scaler=scaler,
                    scheduler=scheduler,
                    supcon_criterion=supcon_criterion,
                    soft_targets=soft_targets,
                    grad_accum_steps=grad_accum_steps,
                    do_step=do_step,
                    max_grad_norm=max_grad_norm,
                    micro_bs=eff_micro_bs if eff_micro_bs > 0 else bsz,
                    use_amp=use_amp,
                    amp_dt=amp_dt,
                    dev=dev,
                    is_dist=is_dist,
                    dist_rank=dist_rank,
                    dist_world_size=dist_world_size,
                )
                running_total += step_total
                for l, lv in step_per_exit.items():
                    running_per_exit[l] += lv

                if is_main and (step_idx == 1 or step_idx % log_interval == 0 or step_idx == total_s1_batches):
                    ep_elapsed = time.perf_counter() - ep_t0
                    sec_per_step = ep_elapsed / float(step_idx)
                    eta_ep = sec_per_step * float(total_s1_batches - step_idx)
                    vram_now = (
                        float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
                        if dev.type == "cuda"
                        else 0.0
                    )
                    print(
                        f"[Exp2 S1 Ep {epoch}/{epochs} | Step {step_idx}/{total_s1_batches} | "
                        f"loss={running_total / step_idx:.4f} | {sec_per_step:.2f}s/step | "
                        f"ETA {_format_eta(eta_ep)} | VRAM {vram_now:.0f}MB]",
                        flush=True,
                    )

            val_s1 = _evaluate_dic_supcon_loss(
                model=model,
                val_loader=val_loader_s1,
                supcon_criterion=supcon_criterion,
                exit_weights=exit_weights,
                exit_layers=sorted_exits,
                num_classes=num_classes,
                smoothing_coeff=smoothing_coeff,
                device=dev,
                use_amp=use_amp,
                amp_dtype=amp_dt,
                eval_seed=seed + 10000,
                micro_batch_size=micro_batch_size,
                is_dist=is_dist,
                dist_rank=dist_rank,
                dist_world_size=dist_world_size,
                sharded_val=(sampler == "pk" and not dry_run),
            )
            epoch_rec: Dict[str, Any] = {
                "epoch": epoch,
                "train_total_loss": running_total / max(1, n_batches),
                "train_exit_losses": {str(l): running_per_exit[l] / max(1, n_batches) for l in sorted_exits},
                "val_total_loss": val_s1["total_loss"],
                "val_exit_losses": val_s1["exit_losses"],
                "lr": float(scheduler.get_last_lr()[0]),
                "epoch_sec": float(time.perf_counter() - ep_t0),
            }
            epoch_logs.append(epoch_rec)
            if val_s1["total_loss"] <= best_s1_val_loss:
                best_s1_val_loss = val_s1["total_loss"]
                if is_main:
                    _save_checkpoint_atomic(model.state_dict(), s1_best_ckpt)
            if is_main:
                _save_checkpoint_atomic(
                    {
                        "epoch": epoch,
                        "stage1_done": epoch >= epochs,
                        "global_step": global_step,
                        "best_s1_val_loss": best_s1_val_loss,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": base_opt.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "scaler_state_dict": scaler.state_dict(),
                        "epoch_logs": epoch_logs,
                        "step_logs": prober.history,
                        "landscape": None,
                        "elapsed_sec": elapsed_prior + float(time.perf_counter() - t0),
                        "rng_state": _capture_rng_state(),
                    },
                    s1_ckpt,
                )
                print(
                    f"[Exp2 SupCon Stage1 | {weighting_mode}] Epoch {epoch}/{epochs} "
                    f"train={epoch_rec['train_total_loss']:.4f} val={val_s1['total_loss']:.4f} "
                    f"best_val={best_s1_val_loss:.4f} time={_format_eta(epoch_rec['epoch_sec'])}",
                    flush=True,
                )
            if is_dist:
                dist.barrier()
            stop_now = False
            if max_run_sec is not None and epoch < epochs:
                local_stop = 1 if (is_main and (time.perf_counter() - t0) >= max_run_sec) else 0
                if is_dist:
                    t_stop = torch.tensor([local_stop], dtype=torch.int32, device=dev)
                    dist.broadcast(t_stop, src=0)
                    stop_now = bool(int(t_stop.item()) == 1)
                else:
                    stop_now = bool(local_stop == 1)
            if stop_now:
                paused_payload = _build_exp2_payload(paused_early=True, paused_stage=1)
                if is_main:
                    print(
                        f"[Exp2] Reached max_run_hours={max_run_hours:.2f}h at Stage 1 epoch {epoch}/{epochs}. "
                        f"Saved checkpoint cleanly for cross-session --resume.",
                        flush=True,
                    )
                    log_file.write_text(json.dumps(paused_payload, indent=2), encoding="utf-8")
                if is_dist:
                    dist.barrier()
                del optimizer, base_opt, scheduler, scaler, model
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                return paused_payload

        if is_main and (not s1_final_ckpt.exists() or start_epoch <= epochs):
            _save_checkpoint_atomic(model.state_dict(), s1_final_ckpt)
        if is_dist:
            dist.barrier()
        del optimizer, base_opt, scheduler, scaler
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if not is_main:
            del model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            dist.barrier()
            return {"experiment": "exp2_supcon", "rank": dist_rank, "delegated_to_rank0": True}

        if landscape is None and landscape_grid_size > 0 and probe_every_n_steps > 0:
            probe_batches = list(itertools.islice(val_loader_s1, 2))

            def _eval_landscape_losses() -> Dict[int, torch.Tensor]:
                acc_losses: Dict[int, List[torch.Tensor]] = {l: [] for l in sorted_exits}
                for b in probe_batches:
                    labels = b["labels"].to(dev, non_blocking=True)
                    soft_targets = get_smooth_labels(
                        labels,
                        classid_list=num_classes,
                        smoothing_coeff=smoothing_coeff,
                    ).to(dev)
                    b_views = _extract_batch_views(b)
                    bsz_b = int(labels.size(0))
                    if bsz_b > 16:
                        stride = max(1, bsz_b // 16)
                        sel_idx = list(range(0, bsz_b, stride))[:16]
                        v1 = _select_move_view(b_views[0], sel_idx, dev)
                        v2 = _select_move_view(b_views[1], sel_idx, dev)
                        soft_targets = soft_targets[sel_idx]
                    else:
                        v1 = _move_view(b_views[0], dev)
                        v2 = _move_view(b_views[1], dev)
                    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                        o1 = model(**v1, compute_projections=True, compute_logits=False)
                        o2 = model(**v2, compute_projections=True, compute_logits=False)
                    p1_f32 = {l: t.float() for l, t in o1.projections_dict.items()}
                    p2_f32 = {l: t.float() for l, t in o2.projections_dict.items()}
                    l_dict = supcon_criterion((p1_f32, p2_f32), soft_targets)
                    for l in sorted_exits:
                        acc_losses[l].append(l_dict[l])
                return {l: torch.stack(acc_losses[l]).mean() for l in sorted_exits}

            landscape = compute_2d_loss_landscape(
                model=model,
                eval_losses_fn=_eval_landscape_losses,
                shallow_key=sorted_exits[0],
                deep_key=sorted_exits[-1],
                weights=exit_weights,
                grid_size=landscape_grid_size,
                span=landscape_span,
                seed=seed,
            )
        if (start_epoch <= epochs and landscape is not None) or not s1_ckpt.exists():
            prev_ck = (
                torch.load(s1_ckpt, map_location="cpu", weights_only=False)
                if s1_ckpt.exists()
                else {}
            )
            _save_checkpoint_atomic(
                {
                    "epoch": epochs,
                    "stage1_done": True,
                    "global_step": global_step,
                    "best_s1_val_loss": best_s1_val_loss,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": prev_ck.get("optimizer_state_dict", {}),
                    "scheduler_state_dict": prev_ck.get("scheduler_state_dict", {}),
                    "scaler_state_dict": prev_ck.get("scaler_state_dict", {}),
                    "epoch_logs": epoch_logs,
                    "step_logs": prober.history,
                    "landscape": landscape,
                    "elapsed_sec": elapsed_prior + float(time.perf_counter() - t0),
                    "rng_state": prev_ck.get("rng_state", _capture_rng_state()),
                },
                s1_ckpt,
            )

        if want_stage2:
            if not (resume and s2_ckpt.exists()):
                src_s1 = s1_best_ckpt if (stage1_ckpt_for_stage2 == "best" and s1_best_ckpt.exists()) else s1_final_ckpt
                if src_s1.exists():
                    model.load_state_dict(torch.load(src_s1, map_location=dev, weights_only=False))
                    print(f"[Exp2 SupCon Stage2] Loaded Stage 1 weights from {src_s1}", flush=True)
            train_loader_s2, val_loader_s2 = _build_loaders(
                data_dir=data_dir,
                batch_size=bs2,
                eval_batch_size=eval_batch_size,
                num_workers=num_workers,
                is_contrastive=False,
                max_samples=max_samples,
                dry_run=dry_run,
                num_classes=num_classes,
                seed=seed,
                transform=aug_tf if use_aug_stage2 else None,
            )
            model.freeze_encoder()
            model.train()
            model.backbone.eval()

            head_params = list(model.exit_heads.parameters())
            opt2 = torch.optim.AdamW(head_params, lr=lr_stage2, weight_decay=weight_decay_stage2)
            scaler2 = torch.amp.GradScaler("cuda", enabled=use_amp and dev.type == "cuda" and amp_dt == torch.float16)
            sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, epochs_stage2), eta_min=0.0)
            start_ep2 = 1
            best_val_acc2 = -1.0
            if resume and s2_ckpt.exists():
                ck2 = torch.load(s2_ckpt, map_location=dev, weights_only=False)
                model.load_state_dict(ck2["model_state_dict"])
                opt2.load_state_dict(ck2["optimizer_state_dict"])
                sched2.load_state_dict(ck2["scheduler_state_dict"])
                if "scaler_state_dict" in ck2 and scaler2.is_enabled():
                    scaler2.load_state_dict(ck2["scaler_state_dict"])
                start_ep2 = int(ck2.get("epoch", 0)) + 1
                stage2_logs = list(ck2.get("stage2_logs", []))
                best_val_acc2 = float(ck2.get("best_val_acc", -1.0))
                elapsed_prior = max(elapsed_prior, float(ck2.get("elapsed_sec", 0.0)))
                _restore_rng_state(ck2.get("rng_state"))
                model.freeze_encoder()
                model.train()
                model.backbone.eval()
                print(f"[Exp2 SupCon Stage2] Resumed from {s2_ckpt} at epoch {start_ep2}/{epochs_stage2}", flush=True)

            for ep2 in range(start_ep2, epochs_stage2 + 1):
                opt2.zero_grad(set_to_none=True)
                tot_ce = 0.0
                nb2 = 0
                for st2, batch in enumerate(train_loader_s2, start=1):
                    nb2 += 1
                    labels = batch["labels"].to(dev, non_blocking=True)
                    inputs = _move_view(batch, dev)
                    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                        out = model(**inputs, compute_projections=False, compute_logits=True)
                        ce_dict = ce_criterion(out.logits_dict, labels)
                        ce_loss = ce_criterion.compute_total_loss(ce_dict)
                    scaler2.scale(ce_loss / float(max(1, grad_accum_steps_stage2))).backward()
                    tot_ce += float(ce_loss.detach().float().item())
                    if st2 % max(1, grad_accum_steps_stage2) == 0 or st2 == len(train_loader_s2):
                        scaler2.step(opt2)
                        scaler2.update()
                        opt2.zero_grad(set_to_none=True)
                sched2.step()
                val_metrics = _evaluate_dic_model(model, val_loader_s2, sorted_exits, dev, use_amp, amp_dt)
                stage2_logs.append(
                    {
                        "epoch": ep2,
                        "train_ce_loss": tot_ce / max(1, nb2),
                        "val_accuracy": val_metrics["accuracy"],
                        "val_ece": val_metrics["ece"],
                    }
                )
                val_l12 = float(val_metrics["accuracy"][str(sorted_exits[-1])])
                if val_l12 >= best_val_acc2:
                    best_val_acc2 = val_l12
                    _save_checkpoint_atomic(model.state_dict(), out_path / "model_best.pt")
                _save_checkpoint_atomic(
                    {
                        "epoch": ep2,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": opt2.state_dict(),
                        "scheduler_state_dict": sched2.state_dict(),
                        "scaler_state_dict": scaler2.state_dict(),
                        "stage2_logs": stage2_logs,
                        "best_val_acc": best_val_acc2,
                        "elapsed_sec": elapsed_prior + float(time.perf_counter() - t0),
                        "rng_state": _capture_rng_state(),
                    },
                    s2_ckpt,
                )
                print(
                    f"[Exp2 SupCon Stage2 Probe] Epoch {ep2}/{epochs_stage2} "
                    f"ce={tot_ce / max(1, nb2):.4f} "
                    f"L{sorted_exits[0]}={val_metrics['accuracy'][str(sorted_exits[0])]:.2f}% "
                    f"L{sorted_exits[-1]}={val_l12:.2f}%",
                    flush=True,
                )
                if max_run_sec is not None and ep2 < epochs_stage2 and (time.perf_counter() - t0) >= max_run_sec:
                    print(
                        f"[Exp2] Reached max_run_hours={max_run_hours:.2f}h at Stage 2 epoch {ep2}/{epochs_stage2}. "
                        f"Saved checkpoint cleanly for cross-session --resume.",
                        flush=True,
                    )
                    paused_payload = _build_exp2_payload(paused_early=True, paused_stage=2)
                    log_file.write_text(json.dumps(paused_payload, indent=2), encoding="utf-8")
                    del model
                    gc.collect()
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    if is_dist:
                        dist.barrier()
                    return paused_payload

        payload = _build_exp2_payload(paused_early=False, paused_stage=None)
        log_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _save_checkpoint_atomic(model.state_dict(), final_ckpt)
        del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if is_dist:
            dist.barrier()
        return payload
    finally:
        if we_init_dist and dist.is_initialized():
            dist.destroy_process_group()


def _forward_incremental_group_view(
    model: DIC,
    view: Dict[str, torch.Tensor],
    cache: Optional[Dict[str, Any]],
    prev_exit: int,
    target_exit: int,
) -> torch.Tensor:
    bb = model.backbone
    if target_exit == 0:
        emb_out, _, _, _ = bb.forward_embeddings_state(
            input_ids=view["input_ids"],
            bbox=view["bbox"],
            pixel_values=view["pixel_values"],
            attention_mask=view["attention_mask"],
            eval_mode=False,
        )
        feat = emb_out.mean(dim=1)
    elif prev_exit < 0:
        emb_out, ext_mask, pos_ids, bbox = bb.forward_embeddings_state(
            input_ids=view["input_ids"],
            bbox=view["bbox"],
            pixel_values=view["pixel_values"],
            attention_mask=view["attention_mask"],
            eval_mode=False,
        )
        rel_pos, rel_2d_pos = bb._compute_rel_pos_biases(pos_ids, bbox)
        h = bb.forward_layer_slice(emb_out, ext_mask, rel_pos, rel_2d_pos, 0, target_exit, eval_mode=False)
        feat = h[:, 0, :]
    elif prev_exit == 0:
        assert cache is not None
        rel_pos, rel_2d_pos = bb._compute_rel_pos_biases(cache["pos_ids"], cache["bbox"])
        h = bb.forward_layer_slice(
            cache["h"], cache["ext_mask"], rel_pos, rel_2d_pos, 0, target_exit, eval_mode=False
        )
        feat = h[:, 0, :]
    else:
        assert cache is not None
        rel_pos = cache.get("rel_pos")
        rel_2d_pos = cache.get("rel_2d_pos")
        if rel_pos is None or rel_2d_pos is None:
            with torch.no_grad():
                rel_pos, rel_2d_pos = bb._compute_rel_pos_biases(cache["pos_ids"], cache["bbox"])
        h = bb.forward_layer_slice(
            cache["h"],
            cache["ext_mask"],
            rel_pos,
            rel_2d_pos,
            prev_exit,
            target_exit,
            eval_mode=False,
        )
        feat = h[:, 0, :]
    return model.projection_heads[str(target_exit)](feat)


def _recompute_incremental_group_view(
    model: DIC,
    view: Dict[str, torch.Tensor],
    cache: Optional[Dict[str, Any]],
    prev_exit: int,
    target_exit: int,
    keep_rel_pos: bool = True,
) -> Dict[str, Any]:
    bb = model.backbone
    if target_exit == 0:
        h0, ext_mask, pos_ids, bbox = bb.forward_embeddings_state(
            input_ids=view["input_ids"],
            bbox=view["bbox"],
            pixel_values=view["pixel_values"],
            attention_mask=view["attention_mask"],
            eval_mode=True,
        )
        return {
            "h": h0,
            "ext_mask": ext_mask,
            "pos_ids": pos_ids,
            "bbox": bbox,
            "rel_pos": None,
            "rel_2d_pos": None,
        }
    if prev_exit < 0:
        h0, ext_mask, pos_ids, bbox = bb.forward_embeddings_state(
            input_ids=view["input_ids"],
            bbox=view["bbox"],
            pixel_values=view["pixel_values"],
            attention_mask=view["attention_mask"],
            eval_mode=True,
        )
        with torch.no_grad():
            rel_pos_new, rel_2d_pos_new = bb._compute_rel_pos_biases(pos_ids, bbox)
        rel_pos_d = rel_pos_new.detach() if isinstance(rel_pos_new, torch.Tensor) else rel_pos_new
        rel_2d_d = rel_2d_pos_new.detach() if isinstance(rel_2d_pos_new, torch.Tensor) else rel_2d_pos_new
        h_new = bb.forward_layer_slice(h0, ext_mask, rel_pos_d, rel_2d_d, 0, target_exit, eval_mode=True)
        return {
            "h": h_new,
            "ext_mask": ext_mask,
            "pos_ids": pos_ids,
            "bbox": bbox,
            "rel_pos": rel_pos_d if keep_rel_pos else None,
            "rel_2d_pos": rel_2d_d if keep_rel_pos else None,
        }
    assert cache is not None
    if prev_exit == 0:
        with torch.no_grad():
            rel_pos_new, rel_2d_pos_new = bb._compute_rel_pos_biases(cache["pos_ids"], cache["bbox"])
        rel_pos_d = rel_pos_new.detach() if isinstance(rel_pos_new, torch.Tensor) else rel_pos_new
        rel_2d_d = rel_2d_pos_new.detach() if isinstance(rel_2d_pos_new, torch.Tensor) else rel_2d_pos_new
        h_new = bb.forward_layer_slice(
            cache["h"], cache["ext_mask"], rel_pos_d, rel_2d_d, 0, target_exit, eval_mode=True
        )
        return {
            "h": h_new,
            "ext_mask": cache["ext_mask"],
            "pos_ids": cache["pos_ids"],
            "bbox": cache["bbox"],
            "rel_pos": rel_pos_d if keep_rel_pos else None,
            "rel_2d_pos": rel_2d_d if keep_rel_pos else None,
        }
    rel_pos = cache.get("rel_pos")
    rel_2d_pos = cache.get("rel_2d_pos")
    if rel_pos is None or rel_2d_pos is None:
        with torch.no_grad():
            rel_pos, rel_2d_pos = bb._compute_rel_pos_biases(cache["pos_ids"], cache["bbox"])
    h_new = bb.forward_layer_slice(
        cache["h"],
        cache["ext_mask"],
        rel_pos,
        rel_2d_pos,
        prev_exit,
        target_exit,
        eval_mode=True,
    )
    return {
        "h": h_new,
        "ext_mask": cache["ext_mask"],
        "pos_ids": cache["pos_ids"],
        "bbox": cache["bbox"],
        "rel_pos": rel_pos if keep_rel_pos else None,
        "rel_2d_pos": rel_2d_pos if keep_rel_pos else None,
    }


def _cache_transfer(cache: Optional[Dict[str, Any]], device: Union[str, torch.device]) -> Optional[Dict[str, Any]]:
    if cache is None:
        return None
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
        for k, v in cache.items()
    }


def _capture_micro_rng(device: torch.device) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    return (
        torch.get_rng_state(),
        torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )


def _restore_micro_rng(state: Tuple[torch.Tensor, Optional[torch.Tensor]], device: torch.device) -> None:
    cpu_state, cuda_state = state
    torch.set_rng_state(cpu_state)
    if cuda_state is not None and device.type == "cuda":
        torch.cuda.set_rng_state(cuda_state, device)


def _run_exp3_gradcache_group_step(
    model: DIC,
    views_raw: Sequence[Dict[str, Any]],
    caches_cpu: Optional[List[List[Optional[Dict[str, Any]]]]],
    prev_exit: int,
    target_exit: int,
    group_params_list: List[nn.Parameter],
    g_opt: Any,
    scaler: torch.amp.GradScaler,
    sched: Any,
    supcon_criterion: MultiExitSupConLoss,
    soft_targets: torch.Tensor,
    grad_accum_steps: int,
    do_step: bool,
    max_grad_norm: float,
    micro_bs: int,
    use_amp: bool,
    amp_dt: torch.dtype,
    dev: torch.device,
    need_recompute: bool,
    is_dist: bool = False,
    dist_rank: int = 0,
    dist_world_size: int = 1,
) -> Tuple[float, Optional[List[List[Optional[Dict[str, Any]]]]]]:
    bsz = int(soft_targets.size(0))
    n_views = len(views_raw)
    eff_mb = max(1, min(bsz, int(micro_bs))) if bsz > 0 else 1
    chunks: List[Tuple[int, int]] = [(s, min(bsz, s + eff_mb)) for s in range(0, bsz, eff_mb)]

    rng_states: List[List[Tuple[torch.Tensor, Optional[torch.Tensor]]]] = []
    per_view_projs: List[torch.Tensor] = []
    with torch.no_grad():
        for v_idx in range(n_views):
            v_rngs: List[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []
            v_projs: List[torch.Tensor] = []
            for c_idx, (s, e) in enumerate(chunks):
                mv = _slice_move_view(views_raw[v_idx], s, e, dev)
                mc = _cache_transfer(caches_cpu[v_idx][c_idx], dev) if caches_cpu is not None else None
                v_rngs.append(_capture_micro_rng(dev))
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                    p = _forward_incremental_group_view(model, mv, mc, prev_exit, target_exit)
                v_projs.append(p.float())
                del mv, mc, p
            rng_states.append(v_rngs)
            per_view_projs.append(torch.cat(v_projs, dim=0))

    local_proj = torch.stack(per_view_projs, dim=1)
    del per_view_projs
    if is_dist:
        counts = _dist_gather_counts(bsz, dev, dist_world_size)
        global_proj = _dist_all_gather_varlen(local_proj, dev, counts)
        global_soft = _dist_all_gather_varlen(soft_targets, dev, counts)
        offset = sum(counts[:dist_rank])
        del local_proj
    else:
        global_proj = local_proj
        global_soft = soft_targets
        offset = 0

    proj_full = global_proj.detach().requires_grad_(True)
    del global_proj
    lv = supcon_criterion.supcon(proj_full, global_soft)
    lv_val = float(lv.detach().item())
    (lv / float(max(1, grad_accum_steps))).backward()
    z_grads = proj_full.grad[offset : offset + bsz].detach()
    del lv, proj_full, global_soft

    for v_idx in range(n_views):
        for c_idx, (s, e) in enumerate(chunks):
            mv = _slice_move_view(views_raw[v_idx], s, e, dev)
            mc = _cache_transfer(caches_cpu[v_idx][c_idx], dev) if caches_cpu is not None else None
            _restore_micro_rng(rng_states[v_idx][c_idx], dev)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                p = _forward_incremental_group_view(model, mv, mc, prev_exit, target_exit)
            proxy_loss = (p.float() * z_grads[s:e, v_idx]).sum()
            scaler.scale(proxy_loss).backward()
            del mv, mc, p, proxy_loss
    del z_grads, rng_states

    if do_step:
        if is_dist:
            for p in group_params_list:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        scaler.unscale_(g_opt)
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(group_params_list, max_grad_norm)
        scaler.step(g_opt)
        scaler.update()
        sched.step()
        g_opt.zero_grad(set_to_none=True)

    next_caches_cpu: Optional[List[List[Optional[Dict[str, Any]]]]] = None
    if need_recompute:
        next_caches_cpu = []
        for v_idx in range(n_views):
            v_caches: List[Optional[Dict[str, Any]]] = []
            for c_idx, (s, e) in enumerate(chunks):
                mv = _slice_move_view(views_raw[v_idx], s, e, dev)
                mc = _cache_transfer(caches_cpu[v_idx][c_idx], dev) if caches_cpu is not None else None
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                    nc_dev = _recompute_incremental_group_view(
                        model, mv, mc, prev_exit, target_exit, keep_rel_pos=False
                    )
                v_caches.append(_cache_transfer(nc_dev, "cpu"))
                del mv, mc, nc_dev
            next_caches_cpu.append(v_caches)
    return lv_val, next_caches_cpu


def _forward_no_recompute_group_view(
    model: DIC,
    view: Dict[str, torch.Tensor],
    h_prev: Optional[torch.Tensor],
    meta: Optional[Dict[str, Any]],
    prev_exit: int,
    target_exit: int,
    return_next_cache: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict[str, Any]]]:
    bb = model.backbone
    next_meta = meta
    if target_exit == 0:
        emb_out, ext_mask, pos_ids, bbox = bb.forward_embeddings_state(
            input_ids=view["input_ids"],
            bbox=view["bbox"],
            pixel_values=view["pixel_values"],
            attention_mask=view["attention_mask"],
            eval_mode=False,
        )
        feat = emb_out.mean(dim=1)
        h_out = emb_out
        if return_next_cache and next_meta is None:
            next_meta = {
                "ext_mask": ext_mask.detach() if isinstance(ext_mask, torch.Tensor) else ext_mask,
                "pos_ids": pos_ids.detach() if isinstance(pos_ids, torch.Tensor) else pos_ids,
                "bbox": bbox.detach() if isinstance(bbox, torch.Tensor) else bbox,
            }
    elif prev_exit < 0:
        emb_out, ext_mask, pos_ids, bbox = bb.forward_embeddings_state(
            input_ids=view["input_ids"],
            bbox=view["bbox"],
            pixel_values=view["pixel_values"],
            attention_mask=view["attention_mask"],
            eval_mode=False,
        )
        rel_pos, rel_2d_pos = bb._compute_rel_pos_biases(pos_ids, bbox)
        h_out = bb.forward_layer_slice(emb_out, ext_mask, rel_pos, rel_2d_pos, 0, target_exit, eval_mode=False)
        feat = h_out[:, 0, :]
        if return_next_cache and next_meta is None:
            next_meta = {
                "ext_mask": ext_mask.detach() if isinstance(ext_mask, torch.Tensor) else ext_mask,
                "pos_ids": pos_ids.detach() if isinstance(pos_ids, torch.Tensor) else pos_ids,
                "bbox": bbox.detach() if isinstance(bbox, torch.Tensor) else bbox,
            }
    elif prev_exit == 0:
        assert h_prev is not None and meta is not None
        rel_pos, rel_2d_pos = bb._compute_rel_pos_biases(meta["pos_ids"], meta["bbox"])
        h_out = bb.forward_layer_slice(
            h_prev, meta["ext_mask"], rel_pos, rel_2d_pos, 0, target_exit, eval_mode=False
        )
        feat = h_out[:, 0, :]
    else:
        assert h_prev is not None and meta is not None
        with torch.no_grad():
            rel_pos, rel_2d_pos = bb._compute_rel_pos_biases(meta["pos_ids"], meta["bbox"])
        h_out = bb.forward_layer_slice(
            h_prev, meta["ext_mask"], rel_pos, rel_2d_pos, prev_exit, target_exit, eval_mode=False
        )
        feat = h_out[:, 0, :]
    proj = model.projection_heads[str(target_exit)](feat)
    next_h = h_out.detach() if return_next_cache else None
    return proj, next_h, next_meta


def _run_exp3_no_recompute_gradcache_step(
    model: DIC,
    views_raw: Sequence[Dict[str, Any]],
    group_specs: Sequence[Tuple[str, int, int]],
    group_params: Dict[str, List[nn.Parameter]],
    opts: Dict[str, Any],
    scalers: Dict[str, torch.amp.GradScaler],
    scheds: Dict[str, Any],
    supcon_criterion: MultiExitSupConLoss,
    soft_targets: torch.Tensor,
    grad_accum_steps: int,
    do_step: bool,
    max_grad_norm: float,
    micro_bs: int,
    use_amp: bool,
    amp_dt: torch.dtype,
    dev: torch.device,
    ddp_rank: int = 0,
    ddp_world_size: int = 1,
) -> Dict[int, float]:
    bsz = int(soft_targets.size(0))
    n_views = len(views_raw)
    n_groups = len(group_specs)
    last_group_idx = n_groups - 1
    chunks: List[Tuple[int, int]] = [(s, min(bsz, s + micro_bs)) for s in range(0, bsz, micro_bs)]

    cache_dev = dev if (dev.type == "cuda" and torch.cuda.mem_get_info(dev)[0] > 4 * (1024**3)) else torch.device("cpu")
    per_group_projs: List[List[List[torch.Tensor]]] = [[[] for _ in range(n_views)] for _ in range(n_groups)]
    per_group_rng: List[List[List[Tuple[torch.Tensor, Optional[torch.Tensor]]]]] = [
        [[] for _ in range(n_views)] for _ in range(n_groups)
    ]
    h_caches_cpu: List[List[List[Optional[torch.Tensor]]]] = [[[] for _ in range(n_views)] for _ in range(n_groups)]
    meta_cpu: List[List[Optional[Dict[str, Any]]]] = [[] for _ in range(n_views)]

    with torch.no_grad():
        for v_idx in range(n_views):
            for s, e in chunks:
                mv = _slice_move_view(views_raw[v_idx], s, e, dev)
                h_cur: Optional[torch.Tensor] = None
                meta_cur: Optional[Dict[str, Any]] = None
                for g_idx, (_, prev_exit, target_exit) in enumerate(group_specs):
                    if g_idx > 0:
                        h_caches_cpu[g_idx][v_idx].append(h_cur.to(cache_dev, non_blocking=False) if h_cur is not None else None)
                    else:
                        h_caches_cpu[g_idx][v_idx].append(None)
                    per_group_rng[g_idx][v_idx].append(_capture_micro_rng(dev))
                    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                        p, h_next, meta_next = _forward_no_recompute_group_view(
                            model=model,
                            view=mv,
                            h_prev=h_cur,
                            meta=meta_cur,
                            prev_exit=prev_exit,
                            target_exit=target_exit,
                            return_next_cache=(g_idx < last_group_idx),
                        )
                    per_group_projs[g_idx][v_idx].append(p.float())
                    h_cur = h_next
                    meta_cur = meta_next
                    del p
                meta_cpu[v_idx].append(_cache_transfer(meta_cur, cache_dev) if meta_cur is not None else None)
                del mv, h_cur, meta_cur

    soft_full, local_s, local_e = _ddp_gather_tensor(soft_targets, ddp_rank, ddp_world_size)
    loss_vals: Dict[int, float] = {}
    z_grads_by_group: List[Optional[torch.Tensor]] = [None for _ in range(n_groups)]
    for g_idx, (_, _, target_exit) in enumerate(group_specs):
        proj_local = torch.stack(
            [torch.cat(per_group_projs[g_idx][vi], dim=0) for vi in range(n_views)],
            dim=1,
        )
        proj_full, _, _ = _ddp_gather_tensor(proj_local, ddp_rank, ddp_world_size)
        proj_full = proj_full.detach().requires_grad_(True)
        lv = supcon_criterion.supcon(proj_full, soft_full)
        loss_vals[target_exit] = float(lv.detach().item())
        (lv / float(max(1, grad_accum_steps))).backward()
        z_grads_by_group[g_idx] = proj_full.grad[local_s:local_e].detach()
        del lv, proj_full, proj_local
    del per_group_projs, soft_full

    for g_idx, (g_name, prev_exit, target_exit) in enumerate(group_specs):
        g_opt = opts.get(g_name)
        zg = z_grads_by_group[g_idx]
        if g_opt is None or zg is None:
            continue
        for other_name, plist in group_params.items():
            req = other_name == g_name
            for p in plist:
                p.requires_grad = req
        for v_idx in range(n_views):
            for c_idx, (s, e) in enumerate(chunks):
                mv = _slice_move_view(views_raw[v_idx], s, e, dev)
                h_in_cpu = h_caches_cpu[g_idx][v_idx][c_idx]
                h_in = h_in_cpu.to(dev, non_blocking=True) if h_in_cpu is not None else None
                meta_in = _cache_transfer(meta_cpu[v_idx][c_idx], dev) if (g_idx > 0 and meta_cpu[v_idx][c_idx] is not None) else None
                _restore_micro_rng(per_group_rng[g_idx][v_idx][c_idx], dev)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                    p, _, _ = _forward_no_recompute_group_view(
                        model=model,
                        view=mv,
                        h_prev=h_in,
                        meta=meta_in,
                        prev_exit=prev_exit,
                        target_exit=target_exit,
                        return_next_cache=False,
                    )
                proxy_loss = (p.float() * zg[s:e, v_idx]).sum()
                scalers[g_name].scale(proxy_loss).backward()
                del mv, h_in, meta_in, p, proxy_loss
        h_caches_cpu[g_idx] = []
        per_group_rng[g_idx] = []
        z_grads_by_group[g_idx] = None
    del meta_cpu, h_caches_cpu, per_group_rng, z_grads_by_group
    gc.collect()

    if do_step:
        for g_name, _, _ in group_specs:
            g_opt = opts.get(g_name)
            if g_opt is None:
                continue
            if ddp_world_size > 1:
                _ddp_allreduce_grads(group_params[g_name], dist.ReduceOp.SUM)
            scalers[g_name].unscale_(g_opt)
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(group_params[g_name], max_grad_norm)
            scalers[g_name].step(g_opt)
            scalers[g_name].update()
            scheds[g_name].step()
            g_opt.zero_grad(set_to_none=True)

    return loss_vals


def _run_exp3_no_recompute_direct_step(
    model: DIC,
    views_dev: Sequence[Dict[str, torch.Tensor]],
    group_specs: Sequence[Tuple[str, int, int]],
    group_params: Dict[str, List[nn.Parameter]],
    opts: Dict[str, Any],
    scalers: Dict[str, torch.amp.GradScaler],
    scheds: Dict[str, Any],
    supcon_criterion: MultiExitSupConLoss,
    soft_targets: torch.Tensor,
    grad_accum_steps: int,
    do_step: bool,
    max_grad_norm: float,
    use_amp: bool,
    amp_dt: torch.dtype,
    dev: torch.device,
    ddp_rank: int = 0,
    ddp_world_size: int = 1,
) -> Dict[int, float]:
    n_views = len(views_dev)
    n_groups = len(group_specs)
    last_group_idx = n_groups - 1
    h_caches_dev: List[List[Optional[torch.Tensor]]] = [[None for _ in range(n_views)] for _ in range(n_groups)]
    meta_dev: List[Optional[Dict[str, Any]]] = [None for _ in range(n_views)]
    per_group_rng: List[List[Tuple[torch.Tensor, Optional[torch.Tensor]]]] = [
        [(_capture_micro_rng(dev)) for _ in range(n_views)] for _ in range(n_groups)
    ]

    soft_full, local_s, local_e = _ddp_gather_tensor(soft_targets, ddp_rank, ddp_world_size)
    loss_vals: Dict[int, float] = {}
    if ddp_world_size > 1:
        per_group_projs_local: List[List[torch.Tensor]] = [[] for _ in range(n_groups)]
        with torch.no_grad():
            for v_idx in range(n_views):
                h_cur: Optional[torch.Tensor] = None
                meta_cur: Optional[Dict[str, Any]] = None
                for g_idx, (_, prev_exit, target_exit) in enumerate(group_specs):
                    h_caches_dev[g_idx][v_idx] = h_cur if g_idx > 0 else None
                    per_group_rng[g_idx][v_idx] = _capture_micro_rng(dev)
                    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                        p, h_next, meta_next = _forward_no_recompute_group_view(
                            model=model,
                            view=views_dev[v_idx],
                            h_prev=h_cur,
                            meta=meta_cur,
                            prev_exit=prev_exit,
                            target_exit=target_exit,
                            return_next_cache=(g_idx < last_group_idx),
                        )
                    per_group_projs_local[g_idx].append(p.float())
                    h_cur = h_next
                    meta_cur = meta_next
                    del p
                meta_dev[v_idx] = meta_cur
        for g_idx, (g_name, prev_exit, target_exit) in enumerate(group_specs):
            g_opt = opts.get(g_name)
            if g_opt is None:
                continue
            proj_local = torch.stack(per_group_projs_local[g_idx], dim=1)
            proj_full, _, _ = _ddp_gather_tensor(proj_local, ddp_rank, ddp_world_size)
            proj_full = proj_full.detach().requires_grad_(True)
            lv = supcon_criterion.supcon(proj_full, soft_full)
            loss_vals[target_exit] = float(lv.detach().item())
            (lv / float(max(1, grad_accum_steps))).backward()
            zg_local = proj_full.grad[local_s:local_e].detach()
            del lv, proj_full, proj_local
            for other_name, plist in group_params.items():
                req = other_name == g_name
                for p in plist:
                    p.requires_grad = req
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                for v_idx in range(n_views):
                    _restore_micro_rng(per_group_rng[g_idx][v_idx], dev)
                    p, _, _ = _forward_no_recompute_group_view(
                        model=model,
                        view=views_dev[v_idx],
                        h_prev=h_caches_dev[g_idx][v_idx],
                        meta=meta_dev[v_idx],
                        prev_exit=prev_exit,
                        target_exit=target_exit,
                        return_next_cache=False,
                    )
                    proxy_loss = (p.float() * zg_local[:, v_idx]).sum()
                    scalers[g_name].scale(proxy_loss).backward()
                    del p, proxy_loss
            h_caches_dev[g_idx] = []
    else:
        with torch.no_grad():
            for v_idx in range(n_views):
                h_cur = None
                meta_cur = None
                for g_idx, (_, prev_exit, target_exit) in enumerate(group_specs):
                    h_caches_dev[g_idx][v_idx] = h_cur if g_idx > 0 else None
                    per_group_rng[g_idx][v_idx] = _capture_micro_rng(dev)
                    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                        p, h_next, meta_next = _forward_no_recompute_group_view(
                            model=model,
                            view=views_dev[v_idx],
                            h_prev=h_cur,
                            meta=meta_cur,
                            prev_exit=prev_exit,
                            target_exit=target_exit,
                            return_next_cache=(g_idx < last_group_idx),
                        )
                    h_cur = h_next
                    meta_cur = meta_next
                    del p
                meta_dev[v_idx] = meta_cur

        for g_idx, (g_name, prev_exit, target_exit) in enumerate(group_specs):
            g_opt = opts.get(g_name)
            if g_opt is None:
                continue
            for other_name, plist in group_params.items():
                req = other_name == g_name
                for p in plist:
                    p.requires_grad = req
            proj_views: List[torch.Tensor] = []
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                for v_idx in range(n_views):
                    _restore_micro_rng(per_group_rng[g_idx][v_idx], dev)
                    p, _, _ = _forward_no_recompute_group_view(
                        model=model,
                        view=views_dev[v_idx],
                        h_prev=h_caches_dev[g_idx][v_idx],
                        meta=meta_dev[v_idx],
                        prev_exit=prev_exit,
                        target_exit=target_exit,
                        return_next_cache=False,
                    )
                    proj_views.append(p.float())
            lv = supcon_criterion.supcon(torch.stack(proj_views, dim=1), soft_targets)
            loss_vals[target_exit] = float(lv.detach().item())
            scalers[g_name].scale(lv / float(max(1, grad_accum_steps))).backward()
            del proj_views, lv
            h_caches_dev[g_idx] = []

    if do_step:
        for g_name, _, _ in group_specs:
            g_opt = opts.get(g_name)
            if g_opt is None:
                continue
            if ddp_world_size > 1:
                _ddp_allreduce_grads(group_params[g_name], dist.ReduceOp.SUM)
            scalers[g_name].unscale_(g_opt)
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(group_params[g_name], max_grad_norm)
            scalers[g_name].step(g_opt)
            scalers[g_name].update()
            scheds[g_name].step()
            g_opt.zero_grad(set_to_none=True)

    return loss_vals


# Source: Exp 3 6-Group Incremental Sequential Recompute SupCon-ST ([0],[1],[4],[8],[10],[12], AIC-Lab Layerwise + SimCLR + ConOSR)
def _run_exp3_groupwise_impl(
    data_dir: Union[str, Path],
    output_dir: Union[str, Path],
    exit_layers: Sequence[int],
    num_classes: int,
    weighting_mode: str,
    gamma: float,
    batch_size: int,
    grad_accum_steps: int,
    sampler: str,
    pk_p: int,
    pk_k: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    exclude_bias_norm: bool,
    warmup_ratio: float,
    warmup_start_lr_ratio: float,
    eta_min_ratio: float,
    temperature: float,
    base_temperature: Optional[float],
    smoothing_coeff: float,
    use_lars: bool,
    lars_eta: float,
    max_grad_norm: float,
    max_shear: float,
    brightness_range: Tuple[float, float],
    p_blur: float,
    blur_sigma: Tuple[float, float],
    noise_std: float,
    p_erase: float,
    epochs_stage2: int,
    batch_size_stage2: Optional[int],
    eval_batch_size: int,
    grad_accum_steps_stage2: int,
    lr_stage2: float,
    weight_decay_stage2: float,
    label_smoothing_stage2: float,
    use_aug_stage2: bool,
    probe_every_n_steps: int,
    landscape_grid_size: int,
    landscape_span: float,
    max_samples: Optional[int],
    num_workers: int,
    seed: int,
    use_amp: bool,
    use_checkpointing: bool,
    dry_run: bool,
    run_stage2_probe: bool,
    resume: bool,
    stage1_ckpt_for_stage2: str,
    n_views: int,
    micro_batch_size: int,
    max_run_hours: Optional[float],
    recompute: bool,
    word_dropout_prob: float,
    bbox_jitter: int,
    early_stopping_patience: int,
    is_dist: bool,
    dist_rank: int,
    dist_world_size: int,
    dev: torch.device,
) -> Dict[str, Any]:
    out_path = Path(output_dir)
    log_file = out_path / "gradient_conflict_log.json"
    final_ckpt = out_path / "model_final.pt"
    s1_ckpt = out_path / "checkpoint_stage1_last.pt"
    s1_best_ckpt = out_path / "stage1_best.pt"
    s1_final_ckpt = out_path / "stage1_final.pt"
    s2_ckpt = out_path / "checkpoint_stage2_last.pt"
    want_stage2 = bool(run_stage2_probe and epochs_stage2 > 0)
    is_main = dist_rank == 0

    set_seed(seed)
    amp_dt = _amp_dtype(dev)
    if is_main:
        out_path.mkdir(parents=True, exist_ok=True)
    if is_dist:
        dist.barrier()

    sorted_exits = sorted({int(l) for l in exit_layers})
    if not sorted_exits or any(l < 0 or l > 12 for l in sorted_exits):
        raise ValueError(f"exit_layers must be integers in [0, 12], got {exit_layers}")

    group_specs: List[Tuple[str, int, int]] = []
    prev_boundary = -1
    for idx, exit_l in enumerate(sorted_exits):
        group_specs.append((f"group{idx + 1}", prev_boundary, exit_l))
        prev_boundary = exit_l
    groups = {g_name: (target_exit,) for g_name, _, target_exit in group_specs}
    if is_dist:
        if is_main:
            _ensure_local_checkpoint(_DEFAULT_CHECKPOINT_DIR)
        dist.barrier()
    model = DIC(
        num_classes=num_classes,
        exit_layers=sorted_exits,
        groups=groups,
        projection_dim=128,
    ).to(dev)

    if use_checkpointing:
        enable_layoutlmv3_checkpointing(model)
    if is_dist:
        for t in list(model.parameters()) + list(model.buffers()):
            dist.broadcast(t.data, src=0)
        if dist_rank > 0:
            set_seed(seed + dist_rank * 1000)

    exit_weights = compute_exit_weights(
        model=model,
        exit_layers=sorted_exits,
        weighting_mode=weighting_mode,
        gamma=gamma,
    )
    probe_layers = tuple(sorted_exits[:-1])
    probe_groups = extract_shared_layer_param_groups(model, probe_layers=probe_layers)
    prober = GradientConflictProber(probe_param_groups=probe_groups)

    resolved_base_temp = temperature if base_temperature is None else base_temperature
    supcon_criterion = MultiExitSupConLoss(
        exit_layers=sorted_exits,
        temperature=temperature,
        base_temperature=resolved_base_temp,
    ).to(dev)
    ce_criterion = MultiExitCELoss(
        exit_layers=sorted_exits,
        label_smoothing=label_smoothing_stage2,
    ).to(dev)

    aug_tf = get_transforms(
        max_shear=max_shear,
        brightness_range=brightness_range,
        p_erase=p_erase,
        noise_std=noise_std,
        p_blur=p_blur,
        blur_sigma=blur_sigma,
    )
    train_loader_s1, val_loader_s1 = _build_loaders(
        data_dir=data_dir,
        batch_size=batch_size,
        eval_batch_size=batch_size,
        num_workers=num_workers,
        is_contrastive=True,
        max_samples=max_samples,
        dry_run=dry_run,
        num_classes=num_classes,
        seed=seed,
        sampler_type=sampler,
        pk_p=pk_p,
        pk_k=pk_k,
        transform=aug_tf,
        n_views=n_views,
        word_dropout_prob=word_dropout_prob,
        bbox_jitter=bbox_jitter,
        dist_rank=dist_rank,
        dist_world_size=dist_world_size,
    )

    grouped_named = _split_sequential_group_named_params(model, group_specs)
    group_params: Dict[str, List[nn.Parameter]] = {
        g_name: [p for _, p in named_list] for g_name, named_list in grouped_named.items()
    }
    all_stage1_params = [p for plist in group_params.values() for p in plist]
    base_opts: Dict[str, torch.optim.Optimizer] = {}
    opts: Dict[str, Any] = {}
    scalers: Dict[str, torch.amp.GradScaler] = {}
    scheds: Dict[str, Any] = {}
    steps_per_epoch = max(1, math.ceil(len(train_loader_s1) / max(1, grad_accum_steps)))
    use_fp16_scaler = use_amp and dev.type == "cuda" and amp_dt == torch.float16
    for g_name, _, _ in group_specs:
        g_param_groups = build_adamw_param_groups(
            grouped_named[g_name],
            weight_decay=weight_decay,
            exclude_bias_norm=exclude_bias_norm,
        )
        if not g_param_groups:
            continue
        b_opt = torch.optim.AdamW(g_param_groups, lr=lr)
        base_opts[g_name] = b_opt
        opts[g_name] = LARSWrapper(b_opt, eta=lars_eta, clip=True) if use_lars else b_opt
        scalers[g_name] = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)
        scheds[g_name] = _build_cosine_warmup_scheduler(
            b_opt,
            total_steps=steps_per_epoch * epochs,
            warmup_ratio=warmup_ratio,
            warmup_start_lr_ratio=warmup_start_lr_ratio,
            eta_min_ratio=eta_min_ratio,
        )

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    epoch_logs: List[Dict[str, Any]] = []
    stage2_logs: List[Dict[str, Any]] = []
    global_step = 0
    start_epoch = 1
    best_s1_val_loss = float("inf")
    epochs_no_improve = 0
    stage1_early_stopped = False
    landscape: Optional[Dict[str, Any]] = None
    elapsed_prior = 0.0
    max_run_sec = float(max_run_hours) * 3600.0 if (max_run_hours is not None and float(max_run_hours) > 0) else None
    bs2 = batch_size_stage2 if batch_size_stage2 is not None else batch_size

    def _build_exp3_payload(paused_early: bool = False, paused_stage: Optional[int] = None) -> Dict[str, Any]:
        wall_time = elapsed_prior + float(time.perf_counter() - t0)
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
            if dev.type == "cuda"
            else 0.0
        )
        return {
            "experiment": "exp3_groupwise",
            "completed": not paused_early,
            "paused_early": paused_early,
            "paused_stage": paused_stage,
            "stage1_early_stopped": stage1_early_stopped,
            "config": {
                "exit_layers": sorted_exits,
                "groups": {k: list(v) for k, v in groups.items()},
                "weighting_mode": weighting_mode,
                "exit_weights": {str(k): v for k, v in exit_weights.items()},
                "gamma": gamma,
                "batch_size": batch_size,
                "grad_accum_steps": grad_accum_steps,
                "n_views": n_views,
                "micro_batch_size": micro_batch_size,
                "max_run_hours": max_run_hours,
                "recompute": recompute,
                "word_dropout_prob": word_dropout_prob,
                "bbox_jitter": bbox_jitter,
                "early_stopping_patience": early_stopping_patience,
                "sampler": sampler,
                "pk_p": pk_p,
                "pk_k": pk_k,
                "epochs": epochs,
                "lr": lr,
                "weight_decay": weight_decay,
                "exclude_bias_norm": exclude_bias_norm,
                "warmup_ratio": warmup_ratio,
                "temperature": temperature,
                "base_temperature": resolved_base_temp,
                "smoothing_coeff": smoothing_coeff,
                "use_lars": use_lars,
                "lars_eta": lars_eta,
                "epochs_stage2": epochs_stage2,
                "batch_size_stage2": bs2,
                "eval_batch_size": eval_batch_size,
                "grad_accum_steps_stage2": grad_accum_steps_stage2,
                "lr_stage2": lr_stage2,
                "weight_decay_stage2": weight_decay_stage2,
                "label_smoothing_stage2": label_smoothing_stage2,
                "use_aug_stage2": use_aug_stage2,
                "seed": seed,
                "dry_run": dry_run,
            },
            "epoch_logs": epoch_logs,
            "stage2_logs": stage2_logs,
            "step_logs": prober.history,
            "summary": prober.summarize(),
            "loss_landscape": landscape,
            "runtime_sec": wall_time,
            "peak_vram_mb": peak_vram_mb,
        }
    if resume and s1_ckpt.exists():
        ck1 = torch.load(s1_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ck1["model_state_dict"])
        saved_opts = ck1.get("opt_state_dicts", {})
        saved_scheds = ck1.get("sched_state_dicts", {})
        saved_scalers = ck1.get("scaler_state_dicts", {})
        for g_name, b_opt in base_opts.items():
            if g_name in saved_opts and saved_opts[g_name]:
                b_opt.load_state_dict(saved_opts[g_name])
            if g_name in saved_scheds and saved_scheds[g_name]:
                scheds[g_name].load_state_dict(saved_scheds[g_name])
            if g_name in saved_scalers and saved_scalers[g_name] and scalers[g_name].is_enabled():
                scalers[g_name].load_state_dict(saved_scalers[g_name])
        stage1_done_saved = bool(ck1.get("stage1_done", False))
        stage1_early_stopped = bool(ck1.get("stage1_early_stopped", False))
        saved_epoch = int(ck1.get("epoch", 0))
        skip_s1 = stage1_early_stopped or (stage1_done_saved and saved_epoch >= epochs)
        epochs_no_improve = int(ck1.get("epochs_no_improve", 0))
        start_epoch = (epochs + 1) if skip_s1 else (saved_epoch + 1)
        global_step = int(ck1.get("global_step", 0))
        best_s1_val_loss = float(ck1.get("best_s1_val_loss", ck1.get("best_s1_loss", float("inf"))))
        epoch_logs = list(ck1.get("epoch_logs", []))
        prober.history = list(ck1.get("step_logs", []))
        landscape = ck1.get("landscape")
        elapsed_prior = float(ck1.get("elapsed_sec", 0.0))
        _restore_rng_state(ck1.get("rng_state"))
        if is_main:
            print(
                f"[Exp3 6-Group {'Recompute' if recompute else 'No-Recompute'} Stage1] Resumed from {s1_ckpt} at epoch {start_epoch}/{epochs} "
                f"(best_val={best_s1_val_loss:.4f})",
                flush=True,
            )
    elif is_dist and dist_rank > 0:
        set_seed(seed + dist_rank * 1000)

    model.unfreeze_encoder()
    model.train()
    total_s1_batches = len(train_loader_s1)
    log_interval = max(1, min(5, total_s1_batches))

    for epoch in range(start_epoch, epochs + 1):
        _set_pk_sampler_epoch(train_loader_s1, epoch - 1)
        ep_t0 = time.perf_counter()
        for g_opt in opts.values():
            g_opt.zero_grad(set_to_none=True)
        running_total = 0.0
        running_per_exit = {l: 0.0 for l in sorted_exits}
        n_batches = 0

        for step_idx, batch in enumerate(train_loader_s1, start=1):
            global_step += 1
            n_batches += 1
            labels = batch["labels"].to(dev, non_blocking=True)
            views_raw = _extract_batch_views(batch)
            if is_dist and (dry_run or sampler != "pk"):
                local_idx = list(range(dist_rank, int(labels.size(0)), dist_world_size))
                views_raw, labels = _slice_raw_views_and_labels(views_raw, labels, local_idx)
            soft_targets = get_smooth_labels(labels, classid_list=num_classes, smoothing_coeff=smoothing_coeff).to(dev)
            bsz = int(labels.size(0))
            eff_micro_bs = (
                int(micro_batch_size)
                if micro_batch_size > 0
                else (8 if (bsz > 32 or len(views_raw) > 2) else (bsz if is_dist else 0))
            )
            use_grad_cache = bool(is_dist or (eff_micro_bs > 0 and (bsz > eff_micro_bs or len(views_raw) > 2)))

            if probe_every_n_steps > 0 and is_main and (global_step == 1 or global_step % probe_every_n_steps == 0):
                for p in all_stage1_params:
                    p.requires_grad = True
                probe_cap = min(bsz, max(2, eff_micro_bs) if eff_micro_bs > 0 else 16, 16)
                if probe_cap < bsz:
                    stride = max(1, bsz // probe_cap)
                    probe_idx = list(range(0, bsz, stride))[:probe_cap]
                    pv1 = _select_move_view(views_raw[0], probe_idx, dev)
                    pv2 = _select_move_view(views_raw[1], probe_idx, dev)
                    probe_soft = soft_targets[probe_idx]
                else:
                    pv1 = _move_view(views_raw[0], dev)
                    pv2 = _move_view(views_raw[1], dev)
                    probe_soft = soft_targets
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                    po1 = model(**pv1, compute_projections=True, compute_logits=False)
                    po2 = model(**pv2, compute_projections=True, compute_logits=False)
                p1_f32 = {l: t.float() for l, t in po1.projections_dict.items()}
                p2_f32 = {l: t.float() for l, t in po2.projections_dict.items()}
                probe_losses = supcon_criterion((p1_f32, p2_f32), probe_soft)
                prober.probe(step=global_step, exit_losses=probe_losses, weights=exit_weights)
                del pv1, pv2, po1, po2, probe_losses

            do_step = (step_idx % max(1, grad_accum_steps) == 0) or (step_idx == total_s1_batches)
            step_loss_sum = 0.0
            last_group_idx = len(group_specs) - 1

            if use_grad_cache and not recompute:
                lv_map = _run_exp3_no_recompute_gradcache_step(
                    model=model,
                    views_raw=views_raw,
                    group_specs=group_specs,
                    group_params=group_params,
                    opts=opts,
                    scalers=scalers,
                    scheds=scheds,
                    supcon_criterion=supcon_criterion,
                    soft_targets=soft_targets,
                    grad_accum_steps=grad_accum_steps,
                    do_step=do_step,
                    max_grad_norm=max_grad_norm,
                    micro_bs=eff_micro_bs,
                    use_amp=use_amp,
                    amp_dt=amp_dt,
                    dev=dev,
                    ddp_rank=dist_rank,
                    ddp_world_size=dist_world_size,
                )
                for target_exit, lv_val in lv_map.items():
                    running_per_exit[target_exit] += lv_val
                    step_loss_sum += float(exit_weights[target_exit]) * lv_val
            elif use_grad_cache:
                caches_cpu: Optional[List[List[Optional[Dict[str, Any]]]]] = None
                for g_idx, (g_name, prev_exit, target_exit) in enumerate(group_specs):
                    g_opt = opts.get(g_name)
                    if g_opt is None:
                        continue
                    for other_name, plist in group_params.items():
                        req = other_name == g_name
                        for p in plist:
                            p.requires_grad = req
                    lv_val, caches_cpu = _run_exp3_gradcache_group_step(
                        model=model,
                        views_raw=views_raw,
                        caches_cpu=caches_cpu,
                        prev_exit=prev_exit,
                        target_exit=target_exit,
                        group_params_list=group_params[g_name],
                        g_opt=g_opt,
                        scaler=scalers[g_name],
                        sched=scheds[g_name],
                        supcon_criterion=supcon_criterion,
                        soft_targets=soft_targets,
                        grad_accum_steps=grad_accum_steps,
                        do_step=do_step,
                        max_grad_norm=max_grad_norm,
                        micro_bs=eff_micro_bs,
                        use_amp=use_amp,
                        amp_dt=amp_dt,
                        dev=dev,
                        need_recompute=(g_idx < last_group_idx),
                        is_dist=is_dist,
                        dist_rank=dist_rank,
                        dist_world_size=dist_world_size,
                    )
                    running_per_exit[target_exit] += lv_val
                    step_loss_sum += float(exit_weights[target_exit]) * lv_val
                del caches_cpu
            elif not recompute:
                views_dev = [_move_view(vr, dev) for vr in views_raw]
                lv_map = _run_exp3_no_recompute_direct_step(
                    model=model,
                    views_dev=views_dev,
                    group_specs=group_specs,
                    group_params=group_params,
                    opts=opts,
                    scalers=scalers,
                    scheds=scheds,
                    supcon_criterion=supcon_criterion,
                    soft_targets=soft_targets,
                    grad_accum_steps=grad_accum_steps,
                    do_step=do_step,
                    max_grad_norm=max_grad_norm,
                    use_amp=use_amp,
                    amp_dt=amp_dt,
                    dev=dev,
                    ddp_rank=dist_rank,
                    ddp_world_size=dist_world_size,
                )
                for target_exit, lv_val in lv_map.items():
                    running_per_exit[target_exit] += lv_val
                    step_loss_sum += float(exit_weights[target_exit]) * lv_val
                del views_dev
            else:
                views_dev = [_move_view(vr, dev) for vr in views_raw]
                caches_dev: List[Optional[Dict[str, Any]]] = [None for _ in views_dev]
                for g_idx, (g_name, prev_exit, target_exit) in enumerate(group_specs):
                    g_opt = opts.get(g_name)
                    if g_opt is None:
                        continue
                    for other_name, plist in group_params.items():
                        req = other_name == g_name
                        for p in plist:
                            p.requires_grad = req
                    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                        proj_views = [
                            _forward_incremental_group_view(model, v_dev, caches_dev[vi], prev_exit, target_exit).float()
                            for vi, v_dev in enumerate(views_dev)
                        ]
                    lv = supcon_criterion.supcon(torch.stack(proj_views, dim=1), soft_targets)
                    lv_val = float(lv.detach().item())
                    running_per_exit[target_exit] += lv_val
                    step_loss_sum += float(exit_weights[target_exit]) * lv_val
                    scalers[g_name].scale(lv / float(max(1, grad_accum_steps))).backward()
                    del proj_views, lv
                    if do_step:
                        scalers[g_name].unscale_(g_opt)
                        if max_grad_norm > 0:
                            torch.nn.utils.clip_grad_norm_(group_params[g_name], max_grad_norm)
                        scalers[g_name].step(g_opt)
                        scalers[g_name].update()
                        scheds[g_name].step()
                        g_opt.zero_grad(set_to_none=True)
                    if g_idx < last_group_idx:
                        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                            caches_dev = [
                                _recompute_incremental_group_view(model, v_dev, caches_dev[vi], prev_exit, target_exit)
                                for vi, v_dev in enumerate(views_dev)
                            ]
                del views_dev, caches_dev
            running_total += step_loss_sum

            if is_main and (step_idx == 1 or step_idx % log_interval == 0 or step_idx == total_s1_batches):
                ep_elapsed = time.perf_counter() - ep_t0
                sec_per_step = ep_elapsed / float(step_idx)
                eta_ep = sec_per_step * float(total_s1_batches - step_idx)
                vram_now = (
                    float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
                    if dev.type == "cuda"
                    else 0.0
                )
                print(
                    f"[Exp3 S1 Ep {epoch}/{epochs} | Step {step_idx}/{total_s1_batches} | "
                    f"loss={running_total / step_idx:.4f} | {sec_per_step:.2f}s/step | "
                    f"ETA {_format_eta(eta_ep)} | VRAM {vram_now:.0f}MB]",
                    flush=True,
                )

        first_g = group_specs[0][0]
        epoch_loss = running_total / max(1, n_batches)
        val_s1 = _evaluate_dic_supcon_loss(
            model=model,
            val_loader=val_loader_s1,
            supcon_criterion=supcon_criterion,
            exit_weights=exit_weights,
            exit_layers=sorted_exits,
            num_classes=num_classes,
            smoothing_coeff=smoothing_coeff,
            device=dev,
            use_amp=use_amp,
            amp_dtype=amp_dt,
            eval_seed=seed + 10000,
            micro_batch_size=micro_batch_size,
            is_dist=is_dist,
            dist_rank=dist_rank,
            dist_world_size=dist_world_size,
            sharded_val=(sampler == "pk" and not dry_run),
        )
        epoch_rec = {
            "epoch": epoch,
            "train_total_loss": epoch_loss,
            "train_exit_losses": {str(l): running_per_exit[l] / max(1, n_batches) for l in sorted_exits},
            "val_total_loss": val_s1["total_loss"],
            "val_exit_losses": val_s1["exit_losses"],
            "lr": float(scheds[first_g].get_last_lr()[0]) if first_g in scheds else lr,
            "epoch_sec": float(time.perf_counter() - ep_t0),
        }
        epoch_logs.append(epoch_rec)
        if val_s1["total_loss"] < best_s1_val_loss:
            best_s1_val_loss = val_s1["total_loss"]
            epochs_no_improve = 0
            if is_main:
                _save_checkpoint_atomic(model.state_dict(), s1_best_ckpt)
        else:
            epochs_no_improve += 1
        early_stop_now = False
        if early_stopping_patience > 0 and epoch < epochs:
            local_es = 1 if (is_main and epochs_no_improve >= early_stopping_patience) else 0
            if is_dist:
                t_es = torch.tensor([local_es], dtype=torch.int32, device=dev)
                dist.broadcast(t_es, src=0)
                early_stop_now = bool(int(t_es.item()) == 1)
            else:
                early_stop_now = bool(local_es == 1)
        if early_stop_now:
            stage1_early_stopped = True
        if is_main:
            _save_checkpoint_atomic(
                {
                    "epoch": epoch,
                    "stage1_done": bool(epoch >= epochs or early_stop_now),
                    "stage1_early_stopped": stage1_early_stopped,
                    "epochs_no_improve": epochs_no_improve,
                    "global_step": global_step,
                    "best_s1_val_loss": best_s1_val_loss,
                    "model_state_dict": model.state_dict(),
                    "opt_state_dicts": {gn: bo.state_dict() for gn, bo in base_opts.items()},
                    "sched_state_dicts": {gn: sc.state_dict() for gn, sc in scheds.items()},
                    "scaler_state_dicts": {gn: sl.state_dict() for gn, sl in scalers.items()},
                    "epoch_logs": epoch_logs,
                    "step_logs": prober.history,
                    "landscape": None,
                    "elapsed_sec": elapsed_prior + float(time.perf_counter() - t0),
                    "rng_state": _capture_rng_state(),
                },
                s1_ckpt,
            )
            print(
                f"[Exp3 6-Group {'Recompute' if recompute else 'No-Recompute'} Stage1] Epoch {epoch}/{epochs} "
                f"train={epoch_loss:.4f} val={val_s1['total_loss']:.4f} "
                f"best_val={best_s1_val_loss:.4f} no_imp={epochs_no_improve} "
                f"time={_format_eta(epoch_rec['epoch_sec'])}",
                flush=True,
            )
            if early_stop_now:
                print(
                    f"[Exp3 Stage1] Early stopping triggered at epoch {epoch}/{epochs} "
                    f"(no val improvement for {epochs_no_improve} epochs; best_val={best_s1_val_loss:.4f}). "
                    f"Proceeding to Stage 2.",
                    flush=True,
                )
        if is_dist:
            dist.barrier()
        if early_stop_now:
            break
        stop_now = False
        if max_run_sec is not None and epoch < epochs:
            local_stop = 1 if (is_main and (time.perf_counter() - t0) >= max_run_sec) else 0
            if is_dist:
                t_stop = torch.tensor([local_stop], dtype=torch.int32, device=dev)
                dist.broadcast(t_stop, src=0)
                stop_now = bool(int(t_stop.item()) == 1)
            else:
                stop_now = bool(local_stop == 1)
        if stop_now:
            paused_payload = _build_exp3_payload(paused_early=True, paused_stage=1)
            if is_main:
                print(
                    f"[Exp3] Reached max_run_hours={max_run_hours:.2f}h at Stage 1 epoch {epoch}/{epochs}. "
                    f"Saved checkpoint cleanly for cross-session --resume.",
                    flush=True,
                )
                log_file.write_text(json.dumps(paused_payload, indent=2), encoding="utf-8")
            if is_dist:
                dist.barrier()
            del opts, base_opts, scheds, scalers, model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            return paused_payload

    for p in all_stage1_params:
        p.requires_grad = True
    if is_main and (not s1_final_ckpt.exists() or start_epoch <= epochs):
        _save_checkpoint_atomic(model.state_dict(), s1_final_ckpt)
    if is_dist:
        dist.barrier()
    del opts, base_opts, scheds, scalers
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    if not is_main:
        del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return {"experiment": "exp3_groupwise", "rank": dist_rank, "delegated_to_rank0": True}

    if landscape is None and landscape_grid_size > 0 and probe_every_n_steps > 0:
        probe_batches = list(itertools.islice(val_loader_s1, 2))

        def _eval_landscape_losses() -> Dict[int, torch.Tensor]:
            acc_losses: Dict[int, List[torch.Tensor]] = {l: [] for l in sorted_exits}
            for b in probe_batches:
                labels = b["labels"].to(dev, non_blocking=True)
                soft_targets = get_smooth_labels(labels, classid_list=num_classes, smoothing_coeff=smoothing_coeff).to(dev)
                b_views = _extract_batch_views(b)
                bsz_b = int(labels.size(0))
                if bsz_b > 16:
                    stride = max(1, bsz_b // 16)
                    sel_idx = list(range(0, bsz_b, stride))[:16]
                    v1 = _select_move_view(b_views[0], sel_idx, dev)
                    v2 = _select_move_view(b_views[1], sel_idx, dev)
                    soft_targets = soft_targets[sel_idx]
                else:
                    v1 = _move_view(b_views[0], dev)
                    v2 = _move_view(b_views[1], dev)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                    o1 = model(**v1, compute_projections=True, compute_logits=False)
                    o2 = model(**v2, compute_projections=True, compute_logits=False)
                p1_f32 = {l: t.float() for l, t in o1.projections_dict.items()}
                p2_f32 = {l: t.float() for l, t in o2.projections_dict.items()}
                l_dict = supcon_criterion((p1_f32, p2_f32), soft_targets)
                for l in sorted_exits:
                    acc_losses[l].append(l_dict[l])
            return {l: torch.stack(acc_losses[l]).mean() for l in sorted_exits}

        landscape = compute_2d_loss_landscape(
            model=model,
            eval_losses_fn=_eval_landscape_losses,
            shallow_key=sorted_exits[0],
            deep_key=sorted_exits[-1],
            weights=exit_weights,
            grid_size=landscape_grid_size,
            span=landscape_span,
            seed=seed,
        )
    if is_main and ((start_epoch <= epochs and landscape is not None) or not s1_ckpt.exists()):
        prev_ck = (
            torch.load(s1_ckpt, map_location="cpu", weights_only=False)
            if s1_ckpt.exists()
            else {}
        )
        _save_checkpoint_atomic(
            {
                "epoch": epochs,
                "stage1_done": True,
                "stage1_early_stopped": stage1_early_stopped,
                "global_step": global_step,
                "best_s1_val_loss": best_s1_val_loss,
                "model_state_dict": model.state_dict(),
                "opt_state_dicts": prev_ck.get("opt_state_dicts", {}),
                "sched_state_dicts": prev_ck.get("sched_state_dicts", {}),
                "scaler_state_dicts": prev_ck.get("scaler_state_dicts", {}),
                "epoch_logs": epoch_logs,
                "step_logs": prober.history,
                "landscape": landscape,
                "elapsed_sec": elapsed_prior + float(time.perf_counter() - t0),
                "rng_state": prev_ck.get("rng_state", _capture_rng_state()),
            },
            s1_ckpt,
        )
    if is_dist:
        dist.barrier()

    if want_stage2:
        if not (resume and s2_ckpt.exists()):
            src_s1 = s1_best_ckpt if (stage1_ckpt_for_stage2 == "best" and s1_best_ckpt.exists()) else s1_final_ckpt
            if src_s1.exists():
                model.load_state_dict(torch.load(src_s1, map_location=dev, weights_only=False))
                if is_main:
                    print(f"[Exp3 Groupwise Stage2] Loaded Stage 1 weights from {src_s1}", flush=True)
        train_loader_s2, val_loader_s2 = _build_loaders(
            data_dir=data_dir,
            batch_size=bs2,
            eval_batch_size=eval_batch_size,
            num_workers=num_workers,
            is_contrastive=False,
            max_samples=max_samples,
            dry_run=dry_run,
            num_classes=num_classes,
            seed=seed,
            transform=aug_tf if use_aug_stage2 else None,
            dist_rank=dist_rank,
            dist_world_size=dist_world_size,
        )
        model.freeze_encoder()
        model.train()
        model.backbone.eval()

        head_params = list(model.exit_heads.parameters())
        opt2 = torch.optim.AdamW(head_params, lr=lr_stage2, weight_decay=weight_decay_stage2)
        scaler2 = torch.amp.GradScaler("cuda", enabled=use_amp and dev.type == "cuda" and amp_dt == torch.float16)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, epochs_stage2), eta_min=0.0)
        start_ep2 = 1
        best_val_acc2 = -1.0
        if resume and s2_ckpt.exists():
            ck2 = torch.load(s2_ckpt, map_location=dev, weights_only=False)
            model.load_state_dict(ck2["model_state_dict"])
            opt2.load_state_dict(ck2["optimizer_state_dict"])
            sched2.load_state_dict(ck2["scheduler_state_dict"])
            if "scaler_state_dict" in ck2 and scaler2.is_enabled():
                scaler2.load_state_dict(ck2["scaler_state_dict"])
            start_ep2 = int(ck2.get("epoch", 0)) + 1
            stage2_logs = list(ck2.get("stage2_logs", []))
            best_val_acc2 = float(ck2.get("best_val_acc", -1.0))
            elapsed_prior = max(elapsed_prior, float(ck2.get("elapsed_sec", 0.0)))
            _restore_rng_state(ck2.get("rng_state"))
            model.freeze_encoder()
            model.train()
            model.backbone.eval()
            print(f"[Exp3 Groupwise Stage2] Resumed from {s2_ckpt} at epoch {start_ep2}/{epochs_stage2}", flush=True)

        for ep2 in range(start_ep2, epochs_stage2 + 1):
            if hasattr(train_loader_s2, "sampler") and hasattr(train_loader_s2.sampler, "set_epoch"):
                train_loader_s2.sampler.set_epoch(ep2 - 1)
            opt2.zero_grad(set_to_none=True)
            tot_ce = 0.0
            nb2 = 0
            for st2, batch in enumerate(train_loader_s2, start=1):
                nb2 += 1
                labels = batch["labels"].to(dev, non_blocking=True)
                inputs = _move_view(batch, dev)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp and dev.type == "cuda"):
                    out = model(**inputs, compute_projections=False, compute_logits=True)
                    ce_dict = ce_criterion(out.logits_dict, labels)
                    ce_loss = ce_criterion.compute_total_loss(ce_dict)
                scaler2.scale(ce_loss / float(max(1, grad_accum_steps_stage2))).backward()
                tot_ce += float(ce_loss.detach().float().item())
                if st2 % max(1, grad_accum_steps_stage2) == 0 or st2 == len(train_loader_s2):
                    if is_dist:
                        _ddp_allreduce_grads(head_params, dist.ReduceOp.AVG)
                    scaler2.step(opt2)
                    scaler2.update()
                    opt2.zero_grad(set_to_none=True)
            sched2.step()
            if is_main:
                val_metrics = _evaluate_dic_model(model, val_loader_s2, sorted_exits, dev, use_amp, amp_dt)
                stage2_logs.append(
                    {
                        "epoch": ep2,
                        "train_ce_loss": tot_ce / max(1, nb2),
                        "val_accuracy": val_metrics["accuracy"],
                        "val_ece": val_metrics["ece"],
                        "val_mean_accuracy": val_metrics["mean_accuracy"],
                        "val_heuristic_accuracy": val_metrics["heuristic_accuracy"],
                        "val_heuristic_avg_exit": val_metrics["heuristic_avg_exit"],
                    }
                )
                val_l12 = float(val_metrics["accuracy"][str(sorted_exits[-1])])
                val_overall = float(val_metrics["heuristic_accuracy"])
                if val_overall >= best_val_acc2:
                    best_val_acc2 = val_overall
                    _save_checkpoint_atomic(model.state_dict(), out_path / "model_best.pt")
                _save_checkpoint_atomic(
                    {
                        "epoch": ep2,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": opt2.state_dict(),
                        "scheduler_state_dict": sched2.state_dict(),
                        "scaler_state_dict": scaler2.state_dict(),
                        "stage2_logs": stage2_logs,
                        "best_val_acc": best_val_acc2,
                        "elapsed_sec": elapsed_prior + float(time.perf_counter() - t0),
                        "rng_state": _capture_rng_state(),
                    },
                    s2_ckpt,
                )
                print(
                    f"[Exp3 Groupwise Stage2 Probe] Epoch {ep2}/{epochs_stage2} "
                    f"ce={tot_ce / max(1, nb2):.4f} "
                    f"overall(heur)={val_overall:.2f}% "
                    f"mean={val_metrics['mean_accuracy']:.2f}% "
                    f"avgL={val_metrics['heuristic_avg_exit']:.2f} "
                    f"L{sorted_exits[0]}={val_metrics['accuracy'][str(sorted_exits[0])]:.2f}% "
                    f"L{sorted_exits[-1]}={val_l12:.2f}%",
                    flush=True,
                )
            stop_s2 = bool(max_run_sec is not None and ep2 < epochs_stage2 and (time.perf_counter() - t0) >= max_run_sec)
            if is_dist:
                sync2 = [stop_s2, best_val_acc2] if is_main else [False, best_val_acc2]
                dist.broadcast_object_list(sync2, src=0)
                stop_s2 = bool(sync2[0])
                best_val_acc2 = float(sync2[1])
                dist.barrier()
            if stop_s2:
                if is_main:
                    print(
                        f"[Exp3] Reached max_run_hours={max_run_hours:.2f}h at Stage 2 epoch {ep2}/{epochs_stage2}. "
                        f"Saved checkpoint cleanly for cross-session --resume.",
                        flush=True,
                    )
                    paused_payload = _build_exp3_payload(paused_early=True, paused_stage=2)
                    log_file.write_text(json.dumps(paused_payload, indent=2), encoding="utf-8")
                else:
                    paused_payload = _build_exp3_payload(paused_early=True, paused_stage=2)
                del model
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                return paused_payload

    payload = _build_exp3_payload(paused_early=False, paused_stage=None)

    if is_main:
        log_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _save_checkpoint_atomic(model.state_dict(), final_ckpt)
    if is_dist:
        dist.barrier()
    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def run_exp3_groupwise(
    data_dir: Union[str, Path],
    output_dir: Union[str, Path],
    exit_layers: Sequence[int] = (0, 1, 4, 8, 10, 12),
    num_classes: int = 16,
    weighting_mode: str = "uniform",
    gamma: float = 0.5,
    batch_size: int = 16,
    grad_accum_steps: int = 1,
    sampler: str = "pk",
    pk_p: int = 8,
    pk_k: int = 2,
    epochs: int = 60,
    lr: float = 5e-5,
    weight_decay: float = 1e-4,
    exclude_bias_norm: bool = True,
    warmup_ratio: float = 0.1,
    warmup_start_lr_ratio: float = 0.1,
    eta_min_ratio: float = 0.0,
    temperature: float = 0.1,
    base_temperature: Optional[float] = None,
    smoothing_coeff: float = 0.1,
    use_lars: bool = False,
    lars_eta: float = 0.02,
    max_grad_norm: float = 1.0,
    max_shear: float = 4.0,
    brightness_range: Tuple[float, float] = (0.8, 1.2),
    p_blur: float = 0.5,
    blur_sigma: Tuple[float, float] = (0.1, 2.0),
    noise_std: float = 8.0,
    p_erase: float = 0.3,
    epochs_stage2: int = 20,
    batch_size_stage2: Optional[int] = None,
    eval_batch_size: int = 1,
    grad_accum_steps_stage2: int = 1,
    lr_stage2: float = 3e-4,
    weight_decay_stage2: float = 0.0,
    label_smoothing_stage2: float = 0.1,
    use_aug_stage2: bool = True,
    probe_every_n_steps: int = 10,
    landscape_grid_size: int = 11,
    landscape_span: float = 0.5,
    max_samples: Optional[int] = None,
    num_workers: int = 0,
    seed: int = 42,
    device: str = "cuda",
    use_amp: bool = True,
    use_checkpointing: bool = True,
    dry_run: bool = False,
    run_stage2_probe: bool = True,
    resume: bool = True,
    stage1_ckpt_for_stage2: str = "best",
    n_views: int = 2,
    micro_batch_size: int = 0,
    max_run_hours: Optional[float] = None,
    recompute: bool = False,
    word_dropout_prob: float = 0.0,
    bbox_jitter: int = 0,
    early_stopping_patience: int = 0,
) -> Dict[str, Any]:
    out_path = Path(output_dir)
    log_file = out_path / "gradient_conflict_log.json"
    final_ckpt = out_path / "model_final.pt"
    want_stage2 = bool(run_stage2_probe and epochs_stage2 > 0)
    if resume and log_file.exists() and final_ckpt.exists():
        saved_log = json.loads(log_file.read_text(encoding="utf-8"))
        done_s1 = bool(saved_log.get("stage1_early_stopped", False) or len(saved_log.get("epoch_logs", [])) >= epochs)
        done_s2 = (not want_stage2) or (len(saved_log.get("stage2_logs", [])) >= epochs_stage2)
        if done_s1 and done_s2:
            if int(os.environ.get("RANK", "0")) == 0:
                print(f"[Exp3 Groupwise] Already completed at {out_path}, loading saved log.", flush=True)
            return saved_log

    is_dist, dist_rank, _, dist_world_size, dev, we_init_dist = _init_exp3_distributed(device)
    try:
        return _run_exp3_groupwise_impl(
            data_dir=data_dir,
            output_dir=output_dir,
            exit_layers=exit_layers,
            num_classes=num_classes,
            weighting_mode=weighting_mode,
            gamma=gamma,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            sampler=sampler,
            pk_p=pk_p,
            pk_k=pk_k,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            exclude_bias_norm=exclude_bias_norm,
            warmup_ratio=warmup_ratio,
            warmup_start_lr_ratio=warmup_start_lr_ratio,
            eta_min_ratio=eta_min_ratio,
            temperature=temperature,
            base_temperature=base_temperature,
            smoothing_coeff=smoothing_coeff,
            use_lars=use_lars,
            lars_eta=lars_eta,
            max_grad_norm=max_grad_norm,
            max_shear=max_shear,
            brightness_range=brightness_range,
            p_blur=p_blur,
            blur_sigma=blur_sigma,
            noise_std=noise_std,
            p_erase=p_erase,
            epochs_stage2=epochs_stage2,
            batch_size_stage2=batch_size_stage2,
            eval_batch_size=eval_batch_size,
            grad_accum_steps_stage2=grad_accum_steps_stage2,
            lr_stage2=lr_stage2,
            weight_decay_stage2=weight_decay_stage2,
            label_smoothing_stage2=label_smoothing_stage2,
            use_aug_stage2=use_aug_stage2,
            probe_every_n_steps=probe_every_n_steps,
            landscape_grid_size=landscape_grid_size,
            landscape_span=landscape_span,
            max_samples=max_samples,
            num_workers=num_workers,
            seed=seed,
            use_amp=use_amp,
            use_checkpointing=use_checkpointing,
            dry_run=dry_run,
            run_stage2_probe=run_stage2_probe,
            resume=resume,
            stage1_ckpt_for_stage2=stage1_ckpt_for_stage2,
            n_views=n_views,
            micro_batch_size=micro_batch_size,
            max_run_hours=max_run_hours,
            recompute=recompute,
            word_dropout_prob=word_dropout_prob,
            bbox_jitter=bbox_jitter,
            early_stopping_patience=early_stopping_patience,
            is_dist=is_dist,
            dist_rank=dist_rank,
            dist_world_size=dist_world_size,
            dev=dev,
        )
    finally:
        if we_init_dist and dist.is_initialized():
            dist.destroy_process_group()
