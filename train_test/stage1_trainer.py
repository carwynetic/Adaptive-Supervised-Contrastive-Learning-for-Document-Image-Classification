from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_processing.data_processing import get_smooth_labels
from model.DIC import DIC
from model.modules.layoutlmv3 import build_compact_extended_mask
from train_test.train_utils import (
    extract_clean_pooled_features,
    move_view,
    optimizer_step_safe,
)
from utils.config import Stage1SupConConfig, compute_group_lr_multipliers
from utils.losses import MultiExitSupConLoss, SupConLoss


@torch.no_grad()
def evaluate_stage1_knn(
    model: DIC,
    train_clean_loader: Any,
    val_clean_loader: Any,
    exit_layers: Sequence[int],
    device: torch.device,
    use_amp: bool,
    amp_dt: torch.dtype,
    k: int = 5,
) -> Dict[str, Any]:
    tr_feats, tr_labels = extract_clean_pooled_features(model, train_clean_loader, exit_layers, device, use_amp, amp_dt)
    va_feats, va_labels = extract_clean_pooled_features(model, val_clean_loader, exit_layers, device, use_amp, amp_dt)

    num_classes = max(int(tr_labels.max().item()), int(va_labels.max().item())) + 1
    k_eff = max(1, min(int(k), int(tr_labels.numel())))
    per_exit_acc: Dict[int, float] = {}

    for l in exit_layers:
        d = tr_feats[l].shape[-1]
        tr_z = F.normalize(F.layer_norm(tr_feats[l], (d,)), p=2, dim=-1)
        va_z = F.normalize(F.layer_norm(va_feats[l], (d,)), p=2, dim=-1)
        sim = torch.mm(va_z, tr_z.T)
        top_vals, top_idx = torch.topk(sim, k=k_eff, dim=-1)
        weights = F.softmax(top_vals / 0.1, dim=-1)
        votes = torch.zeros((va_z.shape[0], num_classes), dtype=torch.float32)
        nbr_labels = tr_labels[top_idx]
        votes.scatter_add_(1, nbr_labels, weights)
        preds = votes.argmax(dim=-1)
        per_exit_acc[l] = float((preds == va_labels).float().mean().item() * 100.0)

    final_l = max(exit_layers)
    mean_acc = float(np.mean(list(per_exit_acc.values())))
    score = 0.5 * per_exit_acc[final_l] + 0.5 * mean_acc
    return {"per_exit_knn_acc": per_exit_acc, "mean_knn_acc": mean_acc, "final_knn_acc": per_exit_acc[final_l], "score": score}


def build_group_specs(exit_layers: Sequence[int]) -> List[Tuple[str, int, int]]:
    sorted_exits = sorted(int(l) for l in exit_layers)
    specs: List[Tuple[str, int, int]] = []
    prev = -1
    for idx, target in enumerate(sorted_exits):
        specs.append((f"g{idx + 1}", prev, target))
        prev = target
    return specs


def partition_group_params(
    model: DIC,
    group_specs: Sequence[Tuple[str, int, int]],
) -> Dict[str, List[Tuple[str, nn.Parameter]]]:
    grouped: Dict[str, List[Tuple[str, nn.Parameter]]] = {g: [] for g, _, _ in group_specs}
    first_group = group_specs[0][0]
    first_tx_group = next((g for g, _, tgt in group_specs if tgt >= 1), first_group)
    exit_to_group = {tgt: g for g, _, tgt in group_specs}

    for name, param in model.named_parameters():
        if name.startswith("exit_heads.") or not param.requires_grad:
            continue
        if name.startswith("projection_heads."):
            parts = name.split(".")
            lid = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else group_specs[-1][2]
            grouped[exit_to_group.get(lid, group_specs[-1][0])].append((name, param))
        elif "encoder.layer." in name:
            idx_str = name.split("encoder.layer.", 1)[1].split(".", 1)[0]
            layer_num = int(idx_str) + 1 if idx_str.isdigit() else 12
            assigned = group_specs[-1][0]
            for g, prev_e, tgt_e in group_specs:
                if prev_e < layer_num <= tgt_e:
                    assigned = g
                    break
            grouped[assigned].append((name, param))
        elif "encoder.rel_pos_" in name:
            grouped[first_tx_group].append((name, param))
        else:
            grouped[first_group].append((name, param))
    return grouped


def build_layer_lr_map(exit_layers: Sequence[int], base_lr: float) -> Dict[int, float]:
    specs = build_group_specs(exit_layers)
    mults = compute_group_lr_multipliers(len(specs))
    lr_map: Dict[int, float] = {}
    for (_, prev_e, tgt_e), mult in zip(specs, mults):
        start_l = max(1, prev_e + 1)
        for layer_num in range(start_l, max(start_l, tgt_e + 1)):
            lr_map[layer_num] = float(base_lr) * float(mult)
    for layer_num in range(1, 13):
        lr_map.setdefault(layer_num, float(base_lr))
    return lr_map


def snapshot_rel_pos_weights(model: DIC) -> Dict[str, torch.Tensor]:
    enc = model.backbone.model.encoder
    snap: Dict[str, torch.Tensor] = {}
    for attr in ("rel_pos_bias", "rel_pos_x_bias", "rel_pos_y_bias"):
        mod = getattr(enc, attr, None)
        if mod is not None and hasattr(mod, "weight"):
            snap[attr] = mod.weight.detach().clone()
    return snap


def restore_rel_pos_weights(model: DIC, snap: Dict[str, torch.Tensor]) -> None:
    enc = model.backbone.model.encoder
    with torch.no_grad():
        for attr, w in snap.items():
            mod = getattr(enc, attr, None)
            if mod is not None and hasattr(mod, "weight"):
                mod.weight.copy_(w)


def choose_cache_device(device: torch.device, est_bytes: int) -> torch.device:
    if device.type != "cuda":
        return torch.device("cpu")
    try:
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if est_bytes < int(0.35 * free_bytes):
            return device
    except Exception:
        pass
    return torch.device("cpu")


def run_projector_warmup(
    model: DIC,
    train_loader: Any,
    s1_cfg: Stage1SupConConfig,
    num_classes: int,
    device: torch.device,
    use_amp: bool,
    amp_dt: torch.dtype,
) -> None:
    if s1_cfg.projector_warmup_epochs <= 0:
        return
    model.freeze_encoder()
    for p in model.projection_heads.parameters():
        p.requires_grad = True
    proj_params = [p for p in model.projection_heads.parameters() if p.requires_grad]
    if not proj_params:
        return

    opt = torch.optim.AdamW(proj_params, lr=float(s1_cfg.projector_warmup_lr), weight_decay=float(s1_cfg.weight_decay))
    criterion = MultiExitSupConLoss(
        exit_layers=model.exit_layers,
        temperature=s1_cfg.temperature,
        base_temperature=s1_cfg.base_temperature,
    )
    amp_enabled = use_amp and device.type == "cuda"
    use_scaler = amp_enabled and amp_dt == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    for ep in range(int(s1_cfg.projector_warmup_epochs)):
        if hasattr(train_loader, "batch_sampler") and hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(1000 + ep)
        model.projection_heads.train()
        ep_loss = 0.0
        n_b = 0
        for batch in train_loader:
            views = batch["views"]
            smooth_lbl = get_smooth_labels(batch["labels"].to(device), num_classes, s1_cfg.smoothing_coeff)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_enabled):
                view_projs: List[Dict[int, torch.Tensor]] = []
                for v in views:
                    out = model(**move_view(v, device), compute_projections=True, compute_logits=False)
                    view_projs.append(out.projections_dict)
                losses = criterion(view_projs, smooth_lbl)
                total_loss = criterion.compute_total_loss(losses)
            if use_scaler:
                scaler.scale(total_loss).backward()
            else:
                total_loss.backward()
            optimizer_step_safe(opt, None, scaler, proj_params, s1_cfg.max_grad_norm, use_scaler)
            ep_loss += float(total_loss.item())
            n_b += 1
        print(f"  [Proj Warmup {ep + 1}/{s1_cfg.projector_warmup_epochs}] Loss={ep_loss / max(1, n_b):.4f}")

    model.unfreeze_encoder()
    if s1_cfg.freeze_word_embeddings:
        model.freeze_word_embeddings()


def train_stage1_epoch_bp(
    model: DIC,
    epoch_batches: List[Dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.amp.GradScaler,
    trainable_params: Sequence[nn.Parameter],
    criterion: MultiExitSupConLoss,
    s1_cfg: Stage1SupConConfig,
    num_classes: int,
    device: torch.device,
    use_amp: bool,
    amp_dt: torch.dtype,
) -> Dict[int, float]:
    model.train()
    amp_enabled = use_amp and device.type == "cuda"
    use_scaler = amp_enabled and amp_dt == torch.float16
    accum = max(1, int(s1_cfg.grad_accum_steps))
    loss_sums: Dict[int, float] = {l: 0.0 for l in model.exit_layers}
    optimizer.zero_grad(set_to_none=True)

    for b_idx, batch in enumerate(epoch_batches):
        views = batch["views"]
        smooth_lbl = get_smooth_labels(batch["labels"].to(device), num_classes, s1_cfg.smoothing_coeff)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_enabled):
            view_projs = [
                model(**move_view(v, device), compute_projections=True, compute_logits=False).projections_dict
                for v in views
            ]
            layer_losses = criterion(view_projs, smooth_lbl)
            total_loss = criterion.compute_total_loss(layer_losses) / float(accum)

        if use_scaler:
            scaler.scale(total_loss).backward()
        else:
            total_loss.backward()

        for l, lv in layer_losses.items():
            loss_sums[l] += float(lv.detach().item())

        if (b_idx + 1) % accum == 0 or (b_idx + 1) == len(epoch_batches):
            optimizer_step_safe(optimizer, scheduler, scaler, trainable_params, s1_cfg.max_grad_norm, use_scaler)
            optimizer.zero_grad(set_to_none=True)

    n = max(1, len(epoch_batches))
    return {l: v / n for l, v in loss_sums.items()}


def train_group_on_cached_boundary(
    model: DIC,
    prev_exit: int,
    target_exit: int,
    cached_batches: List[Dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.amp.GradScaler,
    group_params: Sequence[nn.Parameter],
    supcon_fn: SupConLoss,
    s1_cfg: Stage1SupConConfig,
    num_classes: int,
    device: torch.device,
    use_amp: bool,
    amp_dt: torch.dtype,
) -> float:
    model.train()
    amp_enabled = use_amp and device.type == "cuda"
    use_scaler = amp_enabled and amp_dt == torch.float16
    accum = max(1, int(s1_cfg.grad_accum_steps))
    loss_sum = 0.0
    optimizer.zero_grad(set_to_none=True)

    for b_idx, item in enumerate(cached_batches):
        smooth_lbl = get_smooth_labels(item["labels"].to(device), num_classes, s1_cfg.smoothing_coeff)
        views_meta = item["views"]
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_enabled):
            view_z: List[torch.Tensor] = []
            for vm in views_meta:
                h_in = vm["h"].to(device, non_blocking=True)
                attn_1d = vm["attn_1d"].to(device, non_blocking=True)
                pos_ids = vm["pos_ids"].to(device, dtype=torch.long, non_blocking=True) if vm["pos_ids"] is not None else None
                bbox = vm["bbox"].to(device, dtype=torch.long, non_blocking=True) if vm["bbox"] is not None else None
                vtm = vm["valid_text_mask"].to(device, non_blocking=True)
                ext_mask = build_compact_extended_mask(attn_1d, dtype=h_in.dtype)

                if prev_exit == 0:
                    rel_pos, rel_2d_pos = model.backbone.compute_rel_pos_biases(pos_ids, bbox, h_in)
                else:
                    with torch.no_grad():
                        rel_pos, rel_2d_pos = model.backbone.compute_rel_pos_biases(pos_ids, bbox, h_in)

                h_out = model.backbone.forward_layer_slice(
                    h_in, ext_mask, rel_pos, rel_2d_pos, max(0, prev_exit), target_exit, eval_mode=False
                )
                feat = model.pool_features(h_out, vtm, vm["text_len"])
                view_z.append(model.projection_heads[str(target_exit)](feat))

            z_stack = torch.stack(view_z, dim=1)
            loss = supcon_fn(z_stack, smooth_lbl)
            scaled_loss = loss / float(accum)

        if use_scaler:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        loss_sum += float(loss.detach().item())
        if (b_idx + 1) % accum == 0 or (b_idx + 1) == len(cached_batches):
            optimizer_step_safe(optimizer, scheduler, scaler, group_params, s1_cfg.max_grad_norm, use_scaler)
            optimizer.zero_grad(set_to_none=True)

    return loss_sum / max(1, len(cached_batches))


def train_first_group_raw(
    model: DIC,
    target_exit: int,
    epoch_batches: List[Dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.amp.GradScaler,
    group_params: Sequence[nn.Parameter],
    supcon_fn: SupConLoss,
    s1_cfg: Stage1SupConConfig,
    num_classes: int,
    device: torch.device,
    use_amp: bool,
    amp_dt: torch.dtype,
) -> float:
    model.train()
    amp_enabled = use_amp and device.type == "cuda"
    use_scaler = amp_enabled and amp_dt == torch.float16
    accum = max(1, int(s1_cfg.grad_accum_steps))
    loss_sum = 0.0
    optimizer.zero_grad(set_to_none=True)

    for b_idx, batch in enumerate(epoch_batches):
        views = batch["views"]
        smooth_lbl = get_smooth_labels(batch["labels"].to(device), num_classes, s1_cfg.smoothing_coeff)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_enabled):
            view_z: List[torch.Tensor] = []
            for v in views:
                inp = move_view(v, device)
                emb, attn_1d, pos_ids, bbox, vtm, text_len = model.backbone.forward_embeddings_state(
                    inp["input_ids"], inp["bbox"], inp["pixel_values"], inp.get("attention_mask"), eval_mode=False
                )
                if target_exit == 0:
                    h_out = emb
                else:
                    ext_mask = build_compact_extended_mask(attn_1d, dtype=emb.dtype)
                    rel_pos, rel_2d_pos = model.backbone.compute_rel_pos_biases(pos_ids, bbox, emb)
                    h_out = model.backbone.forward_layer_slice(emb, ext_mask, rel_pos, rel_2d_pos, 0, target_exit, eval_mode=False)
                feat = model.pool_features(h_out, vtm, text_len)
                view_z.append(model.projection_heads[str(target_exit)](feat))

            z_stack = torch.stack(view_z, dim=1)
            loss = supcon_fn(z_stack, smooth_lbl)
            scaled_loss = loss / float(accum)

        if use_scaler:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        loss_sum += float(loss.detach().item())
        if (b_idx + 1) % accum == 0 or (b_idx + 1) == len(epoch_batches):
            optimizer_step_safe(optimizer, scheduler, scaler, group_params, s1_cfg.max_grad_norm, use_scaler)
            optimizer.zero_grad(set_to_none=True)

    return loss_sum / max(1, len(epoch_batches))


def recompute_boundary_from_raw_batch(
    model: DIC,
    batch: Dict[str, Any],
    target_boundary: int,
    device: torch.device,
    cache_dev: torch.device,
    amp_enabled: bool,
    amp_dt: torch.dtype,
) -> Dict[str, Any]:
    v_list: List[Dict[str, Any]] = []
    with torch.no_grad():
        for v in batch["views"]:
            inp = move_view(v, device)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_enabled):
                emb, attn_1d, pos_ids, bbox, vtm, text_len = model.backbone.forward_embeddings_state(
                    inp["input_ids"], inp["bbox"], inp["pixel_values"], inp.get("attention_mask"), eval_mode=True
                )
                if target_boundary == 0:
                    h_b = emb
                else:
                    ext_mask = build_compact_extended_mask(attn_1d, dtype=emb.dtype)
                    rel_pos, rel_2d_pos = model.backbone.compute_rel_pos_biases(pos_ids, bbox, emb)
                    h_b = model.backbone.forward_layer_slice(
                        emb, ext_mask, rel_pos, rel_2d_pos, 0, target_boundary, eval_mode=True
                    )
            v_list.append({
                "h": h_b.to(cache_dev, dtype=amp_dt if amp_enabled else torch.float32),
                "attn_1d": attn_1d.to(cache_dev, dtype=torch.bool),
                "pos_ids": pos_ids.to(cache_dev, dtype=torch.int16) if pos_ids is not None else None,
                "bbox": bbox.to(cache_dev, dtype=torch.int16) if bbox is not None else None,
                "valid_text_mask": vtm.to(cache_dev, dtype=torch.bool),
                "text_len": text_len,
            })
    return {"views": v_list, "labels": batch["labels"]}


def train_stage1_epoch_ep_rec(
    model: DIC,
    epoch_batches: List[Dict[str, Any]],
    group_specs: Sequence[Tuple[str, int, int]],
    group_opts: Dict[str, torch.optim.Optimizer],
    group_scheds: Dict[str, torch.optim.lr_scheduler._LRScheduler],
    group_params: Dict[str, List[nn.Parameter]],
    scaler: torch.amp.GradScaler,
    supcon_fn: SupConLoss,
    s1_cfg: Stage1SupConConfig,
    num_classes: int,
    device: torch.device,
    use_amp: bool,
    amp_dt: torch.dtype,
    epoch_meta: Optional[Dict[str, Any]] = None,
) -> Dict[int, float]:
    amp_enabled = use_amp and device.type == "cuda"
    est_bytes = len(epoch_batches) * s1_cfg.n_views * s1_cfg.batch_size * 709 * 768 * (2 if amp_enabled else 4)
    cache_dev = choose_cache_device(device, est_bytes)
    if epoch_meta is not None:
        epoch_meta["cache_device"] = cache_dev.type if len(group_specs) > 1 else "n/a"
    loss_per_exit: Dict[int, float] = {}

    g0_name, _, g0_target = group_specs[0]
    loss_per_exit[g0_target] = train_first_group_raw(
        model, g0_target, epoch_batches, group_opts[g0_name], group_scheds[g0_name],
        scaler, group_params[g0_name], supcon_fn, s1_cfg, num_classes, device, use_amp, amp_dt,
    )
    if len(group_specs) == 1:
        return loss_per_exit

    cached: List[Dict[str, Any]] = [
        recompute_boundary_from_raw_batch(model, batch, g0_target, device, cache_dev, amp_enabled, amp_dt)
        for batch in epoch_batches
    ]

    for g_idx in range(1, len(group_specs)):
        g_name, prev_e, tgt_e = group_specs[g_idx]
        loss_per_exit[tgt_e] = train_group_on_cached_boundary(
            model, prev_e, tgt_e, cached, group_opts[g_name], group_scheds[g_name],
            scaler, group_params[g_name], supcon_fn, s1_cfg, num_classes, device, use_amp, amp_dt,
        )
        if g_idx < len(group_specs) - 1:
            with torch.no_grad():
                for item in cached:
                    for vm in item["views"]:
                        h_in = vm["h"].to(device, non_blocking=True)
                        attn_1d = vm["attn_1d"].to(device, non_blocking=True)
                        pos_ids = vm["pos_ids"].to(device, dtype=torch.long, non_blocking=True) if vm["pos_ids"] is not None else None
                        bbox = vm["bbox"].to(device, dtype=torch.long, non_blocking=True) if vm["bbox"] is not None else None
                        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_enabled):
                            ext_mask = build_compact_extended_mask(attn_1d, dtype=h_in.dtype)
                            rel_pos, rel_2d_pos = model.backbone.compute_rel_pos_biases(pos_ids, bbox, h_in)
                            h_next = model.backbone.forward_layer_slice(
                                h_in, ext_mask, rel_pos, rel_2d_pos, max(0, prev_e), tgt_e, eval_mode=True
                            )
                        vm["h"] = h_next.to(cache_dev, dtype=amp_dt if amp_enabled else torch.float32)

    del cached
    return loss_per_exit


def step_first_group_single_batch(
    model: DIC,
    target_exit: int,
    batch: Dict[str, Any],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.amp.GradScaler,
    group_params: Sequence[nn.Parameter],
    supcon_fn: SupConLoss,
    s1_cfg: Stage1SupConConfig,
    num_classes: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dt: torch.dtype,
    use_scaler: bool,
    accum: int,
    do_step: bool,
) -> float:
    model.train()
    smooth_lbl = get_smooth_labels(batch["labels"].to(device), num_classes, s1_cfg.smoothing_coeff)
    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_enabled):
        view_z: List[torch.Tensor] = []
        for v in batch["views"]:
            inp = move_view(v, device)
            emb, attn_1d, pos_ids, bbox, vtm, text_len = model.backbone.forward_embeddings_state(
                inp["input_ids"], inp["bbox"], inp["pixel_values"], inp.get("attention_mask"), eval_mode=False
            )
            if target_exit == 0:
                h_out = emb
            else:
                ext_mask = build_compact_extended_mask(attn_1d, dtype=emb.dtype)
                rel_pos, rel_2d_pos = model.backbone.compute_rel_pos_biases(pos_ids, bbox, emb)
                h_out = model.backbone.forward_layer_slice(emb, ext_mask, rel_pos, rel_2d_pos, 0, target_exit, eval_mode=False)
            feat = model.pool_features(h_out, vtm, text_len)
            view_z.append(model.projection_heads[str(target_exit)](feat))
        loss = supcon_fn(torch.stack(view_z, dim=1), smooth_lbl)
        scaled_loss = loss / float(accum)

    if use_scaler:
        scaler.scale(scaled_loss).backward()
    else:
        scaled_loss.backward()

    if do_step:
        optimizer_step_safe(optimizer, scheduler, scaler, group_params, s1_cfg.max_grad_norm, use_scaler)
        optimizer.zero_grad(set_to_none=True)
    return float(loss.detach().item())


def step_deeper_group_single_batch(
    model: DIC,
    prev_exit: int,
    target_exit: int,
    boundary_item: Dict[str, Any],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.amp.GradScaler,
    group_params: Sequence[nn.Parameter],
    supcon_fn: SupConLoss,
    s1_cfg: Stage1SupConConfig,
    num_classes: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dt: torch.dtype,
    use_scaler: bool,
    accum: int,
    do_step: bool,
) -> float:
    model.train()
    smooth_lbl = get_smooth_labels(boundary_item["labels"].to(device), num_classes, s1_cfg.smoothing_coeff)
    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_enabled):
        view_z: List[torch.Tensor] = []
        for vm in boundary_item["views"]:
            h_in = vm["h"].to(device, non_blocking=True)
            attn_1d = vm["attn_1d"].to(device, non_blocking=True)
            pos_ids = vm["pos_ids"].to(device, dtype=torch.long, non_blocking=True) if vm["pos_ids"] is not None else None
            bbox = vm["bbox"].to(device, dtype=torch.long, non_blocking=True) if vm["bbox"] is not None else None
            vtm = vm["valid_text_mask"].to(device, non_blocking=True)
            ext_mask = build_compact_extended_mask(attn_1d, dtype=h_in.dtype)
            if prev_exit == 0:
                rel_pos, rel_2d_pos = model.backbone.compute_rel_pos_biases(pos_ids, bbox, h_in)
            else:
                with torch.no_grad():
                    rel_pos, rel_2d_pos = model.backbone.compute_rel_pos_biases(pos_ids, bbox, h_in)
            h_out = model.backbone.forward_layer_slice(
                h_in, ext_mask, rel_pos, rel_2d_pos, max(0, prev_exit), target_exit, eval_mode=False
            )
            feat = model.pool_features(h_out, vtm, vm["text_len"])
            view_z.append(model.projection_heads[str(target_exit)](feat))
        loss = supcon_fn(torch.stack(view_z, dim=1), smooth_lbl)
        scaled_loss = loss / float(accum)

    if use_scaler:
        scaler.scale(scaled_loss).backward()
    else:
        scaled_loss.backward()

    if do_step:
        optimizer_step_safe(optimizer, scheduler, scaler, group_params, s1_cfg.max_grad_norm, use_scaler)
        optimizer.zero_grad(set_to_none=True)
    return float(loss.detach().item())


def train_stage1_epoch_batch_rec(
    model: DIC,
    epoch_batches: List[Dict[str, Any]],
    group_specs: Sequence[Tuple[str, int, int]],
    group_opts: Dict[str, torch.optim.Optimizer],
    group_scheds: Dict[str, torch.optim.lr_scheduler._LRScheduler],
    group_params: Dict[str, List[nn.Parameter]],
    scaler: torch.amp.GradScaler,
    supcon_fn: SupConLoss,
    s1_cfg: Stage1SupConConfig,
    num_classes: int,
    device: torch.device,
    use_amp: bool,
    amp_dt: torch.dtype,
    epoch_meta: Optional[Dict[str, Any]] = None,
) -> Dict[int, float]:
    amp_enabled = use_amp and device.type == "cuda"
    use_scaler = amp_enabled and amp_dt == torch.float16
    accum = max(1, int(s1_cfg.grad_accum_steps))
    if epoch_meta is not None:
        epoch_meta["cache_device"] = "batch_only"

    for opt in group_opts.values():
        opt.zero_grad(set_to_none=True)

    loss_sums: Dict[int, float] = {tgt_e: 0.0 for _, _, tgt_e in group_specs}
    n_batches = len(epoch_batches)
    g0_name, _, g0_target = group_specs[0]

    for b_idx, batch in enumerate(epoch_batches):
        do_step = ((b_idx + 1) % accum == 0) or ((b_idx + 1) == n_batches)
        loss_sums[g0_target] += step_first_group_single_batch(
            model, g0_target, batch, group_opts[g0_name], group_scheds[g0_name], scaler,
            group_params[g0_name], supcon_fn, s1_cfg, num_classes, device, amp_enabled, amp_dt, use_scaler, accum, do_step,
        )
        if len(group_specs) == 1:
            continue

        b_item = recompute_boundary_from_raw_batch(model, batch, g0_target, device, device, amp_enabled, amp_dt)
        for g_idx in range(1, len(group_specs)):
            g_name, prev_e, tgt_e = group_specs[g_idx]
            loss_sums[tgt_e] += step_deeper_group_single_batch(
                model, prev_e, tgt_e, b_item, group_opts[g_name], group_scheds[g_name], scaler,
                group_params[g_name], supcon_fn, s1_cfg, num_classes, device, amp_enabled, amp_dt, use_scaler, accum, do_step,
            )
            if g_idx < len(group_specs) - 1:
                with torch.no_grad():
                    for vm in b_item["views"]:
                        h_in = vm["h"]
                        attn_1d = vm["attn_1d"]
                        pos_ids = vm["pos_ids"].to(dtype=torch.long) if vm["pos_ids"] is not None else None
                        bbox = vm["bbox"].to(dtype=torch.long) if vm["bbox"] is not None else None
                        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_enabled):
                            ext_mask = build_compact_extended_mask(attn_1d, dtype=h_in.dtype)
                            rel_pos, rel_2d_pos = model.backbone.compute_rel_pos_biases(pos_ids, bbox, h_in)
                            h_next = model.backbone.forward_layer_slice(
                                h_in, ext_mask, rel_pos, rel_2d_pos, max(0, prev_e), tgt_e, eval_mode=True
                            )
                        vm["h"] = h_next.to(dtype=amp_dt if amp_enabled else torch.float32)

    n = max(1, n_batches)
    return {l: v / n for l, v in loss_sums.items()}


def train_stage1_epoch_batch_norec(
    model: DIC,
    epoch_batches: List[Dict[str, Any]],
    group_specs: Sequence[Tuple[str, int, int]],
    group_opts: Dict[str, torch.optim.Optimizer],
    group_scheds: Dict[str, torch.optim.lr_scheduler._LRScheduler],
    group_params: Dict[str, List[nn.Parameter]],
    scaler: torch.amp.GradScaler,
    supcon_fn: SupConLoss,
    s1_cfg: Stage1SupConConfig,
    num_classes: int,
    device: torch.device,
    use_amp: bool,
    amp_dt: torch.dtype,
    epoch_meta: Optional[Dict[str, Any]] = None,
) -> Dict[int, float]:
    amp_enabled = use_amp and device.type == "cuda"
    use_scaler = amp_enabled and amp_dt == torch.float16
    accum = max(1, int(s1_cfg.grad_accum_steps))
    if epoch_meta is not None:
        epoch_meta["cache_device"] = "batch_only"

    for opt in group_opts.values():
        opt.zero_grad(set_to_none=True)

    loss_sums: Dict[int, float] = {tgt_e: 0.0 for _, _, tgt_e in group_specs}
    n_batches = len(epoch_batches)
    g0_name, _, g0_target = group_specs[0]
    boundary_layers = [prev_e for _, prev_e, _ in group_specs[1:]]
    max_boundary = max(boundary_layers) if boundary_layers else 0

    for b_idx, batch in enumerate(epoch_batches):
        do_step = ((b_idx + 1) % accum == 0) or ((b_idx + 1) == n_batches)
        if len(group_specs) == 1:
            loss_sums[g0_target] += step_first_group_single_batch(
                model, g0_target, batch, group_opts[g0_name], group_scheds[g0_name], scaler,
                group_params[g0_name], supcon_fn, s1_cfg, num_classes, device, amp_enabled, amp_dt, use_scaler, accum, do_step,
            )
            continue

        pre_rel_pos = snapshot_rel_pos_weights(model)
        per_b_views: Dict[int, List[Dict[str, Any]]] = {b: [] for b in boundary_layers}
        with torch.no_grad():
            for v in batch["views"]:
                inp = move_view(v, device)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_enabled):
                    emb, attn_1d, pos_ids, bbox, vtm, text_len = model.backbone.forward_embeddings_state(
                        inp["input_ids"], inp["bbox"], inp["pixel_values"], inp.get("attention_mask"), eval_mode=True
                    )
                    ext_mask = build_compact_extended_mask(attn_1d, dtype=emb.dtype)
                    rel_pos, rel_2d_pos = model.backbone.compute_rel_pos_biases(pos_ids, bbox, emb)
                    if max_boundary > 0:
                        _, captured = model.backbone.forward_layer_slice(
                            emb, ext_mask, rel_pos, rel_2d_pos, 0, max_boundary,
                            eval_mode=True, capture_layers=boundary_layers,
                        )
                    else:
                        captured = {0: emb}
                attn_s = attn_1d.to(dtype=torch.bool)
                pos_s = pos_ids.to(dtype=torch.int16) if pos_ids is not None else None
                bbox_s = bbox.to(dtype=torch.int16) if bbox is not None else None
                vtm_s = vtm.to(dtype=torch.bool)
                for b in boundary_layers:
                    per_b_views[b].append({
                        "h": captured[b].to(dtype=amp_dt if amp_enabled else torch.float32),
                        "attn_1d": attn_s,
                        "pos_ids": pos_s,
                        "bbox": bbox_s,
                        "valid_text_mask": vtm_s,
                        "text_len": text_len,
                    })

        loss_sums[g0_target] += step_first_group_single_batch(
            model, g0_target, batch, group_opts[g0_name], group_scheds[g0_name], scaler,
            group_params[g0_name], supcon_fn, s1_cfg, num_classes, device, amp_enabled, amp_dt, use_scaler, accum, do_step,
        )

        post_g1_rel_pos = snapshot_rel_pos_weights(model)
        restore_rel_pos_weights(model, pre_rel_pos)
        try:
            for g_name, prev_e, tgt_e in group_specs[1:]:
                b_item = {"views": per_b_views[prev_e], "labels": batch["labels"]}
                loss_sums[tgt_e] += step_deeper_group_single_batch(
                    model, prev_e, tgt_e, b_item, group_opts[g_name], group_scheds[g_name], scaler,
                    group_params[g_name], supcon_fn, s1_cfg, num_classes, device, amp_enabled, amp_dt, use_scaler, accum, do_step,
                )
        finally:
            restore_rel_pos_weights(model, post_g1_rel_pos)

    n = max(1, n_batches)
    return {l: v / n for l, v in loss_sums.items()}


def train_stage1_epoch_ep_norec(
    model: DIC,
    epoch_batches: List[Dict[str, Any]],
    group_specs: Sequence[Tuple[str, int, int]],
    group_opts: Dict[str, torch.optim.Optimizer],
    group_scheds: Dict[str, torch.optim.lr_scheduler._LRScheduler],
    group_params: Dict[str, List[nn.Parameter]],
    scaler: torch.amp.GradScaler,
    supcon_fn: SupConLoss,
    s1_cfg: Stage1SupConConfig,
    num_classes: int,
    device: torch.device,
    use_amp: bool,
    amp_dt: torch.dtype,
    epoch_meta: Optional[Dict[str, Any]] = None,
) -> Dict[int, float]:
    amp_enabled = use_amp and device.type == "cuda"
    loss_per_exit: Dict[int, float] = {}
    g0_name, _, g0_target = group_specs[0]

    if len(group_specs) == 1:
        if epoch_meta is not None:
            epoch_meta["cache_device"] = "n/a"
        loss_per_exit[g0_target] = train_first_group_raw(
            model, g0_target, epoch_batches, group_opts[g0_name], group_scheds[g0_name],
            scaler, group_params[g0_name], supcon_fn, s1_cfg, num_classes, device, use_amp, amp_dt,
        )
        return loss_per_exit

    boundary_layers = [prev_e for _, prev_e, _ in group_specs[1:]]
    max_boundary = max(boundary_layers)
    est_bytes = len(boundary_layers) * len(epoch_batches) * s1_cfg.n_views * s1_cfg.batch_size * 709 * 768 * (2 if amp_enabled else 4)
    cache_dev = choose_cache_device(device, est_bytes)
    if epoch_meta is not None:
        epoch_meta["cache_device"] = cache_dev.type
    pre_rel_pos = snapshot_rel_pos_weights(model)

    cached_by_boundary: Dict[int, List[Dict[str, Any]]] = {b: [] for b in boundary_layers}
    with torch.no_grad():
        for batch in epoch_batches:
            per_b_views: Dict[int, List[Dict[str, Any]]] = {b: [] for b in boundary_layers}
            for v in batch["views"]:
                inp = move_view(v, device)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_enabled):
                    emb, attn_1d, pos_ids, bbox, vtm, text_len = model.backbone.forward_embeddings_state(
                        inp["input_ids"], inp["bbox"], inp["pixel_values"], inp.get("attention_mask"), eval_mode=True
                    )
                    ext_mask = build_compact_extended_mask(attn_1d, dtype=emb.dtype)
                    rel_pos, rel_2d_pos = model.backbone.compute_rel_pos_biases(pos_ids, bbox, emb)
                    if max_boundary > 0:
                        _, captured = model.backbone.forward_layer_slice(
                            emb, ext_mask, rel_pos, rel_2d_pos, 0, max_boundary,
                            eval_mode=True, capture_layers=boundary_layers,
                        )
                    else:
                        captured = {0: emb}

                attn_s = attn_1d.to(cache_dev, dtype=torch.bool)
                pos_s = pos_ids.to(cache_dev, dtype=torch.int16) if pos_ids is not None else None
                bbox_s = bbox.to(cache_dev, dtype=torch.int16) if bbox is not None else None
                vtm_s = vtm.to(cache_dev, dtype=torch.bool)
                for b in boundary_layers:
                    per_b_views[b].append({
                        "h": captured[b].to(cache_dev, dtype=amp_dt if amp_enabled else torch.float32),
                        "attn_1d": attn_s,
                        "pos_ids": pos_s,
                        "bbox": bbox_s,
                        "valid_text_mask": vtm_s,
                        "text_len": text_len,
                    })
            for b in boundary_layers:
                cached_by_boundary[b].append({"views": per_b_views[b], "labels": batch["labels"]})

    loss_per_exit[g0_target] = train_first_group_raw(
        model, g0_target, epoch_batches, group_opts[g0_name], group_scheds[g0_name],
        scaler, group_params[g0_name], supcon_fn, s1_cfg, num_classes, device, use_amp, amp_dt,
    )

    post_g1_rel_pos = snapshot_rel_pos_weights(model)
    restore_rel_pos_weights(model, pre_rel_pos)
    try:
        for g_name, prev_e, tgt_e in group_specs[1:]:
            loss_per_exit[tgt_e] = train_group_on_cached_boundary(
                model, prev_e, tgt_e, cached_by_boundary[prev_e], group_opts[g_name], group_scheds[g_name],
                scaler, group_params[g_name], supcon_fn, s1_cfg, num_classes, device, use_amp, amp_dt,
            )
            cached_by_boundary[prev_e] = []
    finally:
        restore_rel_pos_weights(model, post_g1_rel_pos)

    del cached_by_boundary
    return loss_per_exit
