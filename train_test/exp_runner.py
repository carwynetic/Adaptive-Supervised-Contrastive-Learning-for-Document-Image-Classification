from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn

from model.DIC import DIC
from model.modules.layoutlmv3 import enable_layoutlmv3_checkpointing
from train_test.stage1_trainer import (
    build_group_specs,
    build_layer_lr_map,
    evaluate_stage1_knn,
    partition_group_params,
    run_projector_warmup,
    train_stage1_epoch_batch_norec,
    train_stage1_epoch_batch_rec,
    train_stage1_epoch_bp,
    train_stage1_epoch_ep_norec,
    train_stage1_epoch_ep_rec,
)
from train_test.stage2_trainer import run_stage2_cached
from train_test.train_utils import (
    amp_dtype,
    build_clean_loader,
    build_contrastive_loader,
    build_cosine_scheduler,
    read_cuda_peak_mb,
    reset_cuda_peak,
    resolve_device,
    save_atomic,
    set_seed,
)
from utils.config import (
    Stage1SupConConfig,
    Stage2ClassifierConfig,
    build_adamw_param_groups,
    compute_group_lr_multipliers,
)
from utils.losses import MultiExitSupConLoss, SupConLoss


def run_dic_experiment(
    data_dir: Union[str, Path],
    output_dir: Union[str, Path],
    exit_layers: Sequence[int] = (1, 4, 8, 10, 12),
    num_classes: int = 16,
    s1_cfg: Optional[Stage1SupConConfig] = None,
    s2_cfg: Optional[Stage2ClassifierConfig] = None,
    seed: int = 42,
    device: str = "cuda",
    num_workers: int = 0,
    use_amp: bool = True,
    use_checkpointing: bool = False,
    preload_images: bool = True,
    config_dir: Optional[Union[str, Path]] = None,
    checkpoint_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    s1 = s1_cfg or Stage1SupConConfig()
    s2 = s2_cfg or Stage2ClassifierConfig()
    strategy = str(s1.strategy).lower().strip()
    if strategy not in ("bp", "ep_rec", "ep_norec", "batch_rec", "batch_norec"):
        raise ValueError(f"Unsupported DIC strategy: {strategy}. Choose 'bp', 'ep_rec', 'ep_norec', 'batch_rec', or 'batch_norec'.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_file = out_dir / "run_summary.json"
    best_model_file = out_dir / "model_best.pt"
    ckpt_s1_best = out_dir / "stage1_best.pt"

    set_seed(seed)
    dev = resolve_device(device)
    amp_dt = amp_dtype(dev)
    amp_enabled = use_amp and dev.type == "cuda"
    use_scaler = amp_enabled and amp_dt == torch.float16
    sorted_exits = tuple(sorted(int(l) for l in exit_layers))

    print(
        f"[DIC:{strategy}] Exits={list(sorted_exits)} | Dev={dev} ({amp_dt}) | "
        f"S1_ep={s1.epochs} bs={s1.batch_size} tau={s1.temperature} eps={s1.smoothing_coeff} | "
        f"S2_ep={s2.epochs}"
    )

    model = DIC(
        num_classes=num_classes,
        exit_layers=sorted_exits,
        projection_dim=s1.projection_dim,
        projection_hidden_dim=s1.projection_hidden_dim,
        dropout_prob=s2.dropout,
        config_dir=config_dir,
        checkpoint_dir=checkpoint_dir,
        include_projectors=True,
    ).to(dev)

    if use_checkpointing:
        enable_layoutlmv3_checkpointing(model)
    if s1.freeze_word_embeddings:
        model.freeze_word_embeddings()

    train_s1_loader = build_contrastive_loader(
        data_dir, s1, seed, num_workers, preload_images, config_dir
    )
    train_clean_loader = build_clean_loader(
        data_dir, "train", s2.eval_batch_size, seed, num_workers, preload_images, False, config_dir
    )
    val_clean_loader = build_clean_loader(
        data_dir, "val", s2.eval_batch_size, seed, num_workers, preload_images, False, config_dir
    )

    num_batches = len(train_s1_loader)
    steps_per_epoch = max(1, math.ceil(num_batches / max(1, int(s1.grad_accum_steps))))
    total_steps = max(1, int(s1.epochs) * steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    group_specs = build_group_specs(sorted_exits)
    bp_opt: Optional[torch.optim.Optimizer] = None
    bp_sched: Optional[torch.optim.lr_scheduler._LRScheduler] = None
    bp_params: List[nn.Parameter] = []
    group_opts: Dict[str, torch.optim.Optimizer] = {}
    group_scheds: Dict[str, torch.optim.lr_scheduler._LRScheduler] = {}
    group_params_map: Dict[str, List[nn.Parameter]] = {}

    if strategy == "bp":
        named_s1 = [(n, p) for n, p in model.named_parameters() if p.requires_grad and not n.startswith("exit_heads.")]
        bp_params = [p for _, p in named_s1]
        layer_lr_map = build_layer_lr_map(sorted_exits, s1.lr)
        pgs = build_adamw_param_groups(
            named_s1,
            lr=s1.lr,
            weight_decay=s1.weight_decay,
            exclude_bias_norm=s1.exclude_bias_norm,
            embed_lr_mult=s1.embed_lr_mult,
            projector_lr_mult=s1.projector_lr_mult,
            layer_lr_map=layer_lr_map,
        )
        bp_opt = torch.optim.AdamW(pgs)
        bp_sched = build_cosine_scheduler(bp_opt, total_steps, s1.warmup_ratio, s1.warmup_start_lr_ratio, s1.eta_min_ratio)
    else:
        part_named = partition_group_params(model, group_specs)
        mults = compute_group_lr_multipliers(len(group_specs))
        for (g_name, _, _), mult in zip(group_specs, mults):
            g_named = part_named[g_name]
            g_lr = float(s1.lr) * float(mult)
            pgs = build_adamw_param_groups(
                g_named,
                lr=g_lr,
                weight_decay=s1.weight_decay,
                exclude_bias_norm=s1.exclude_bias_norm,
                embed_lr_mult=s1.embed_lr_mult,
                projector_lr_mult=s1.projector_lr_mult,
                layer_lr_map=None,
            )
            opt_g = torch.optim.AdamW(pgs)
            group_opts[g_name] = opt_g
            group_scheds[g_name] = build_cosine_scheduler(opt_g, total_steps, s1.warmup_ratio, s1.warmup_start_lr_ratio, s1.eta_min_ratio)
            group_params_map[g_name] = [p for _, p in g_named]

    best_s1_score = -1.0
    best_s1_epoch = 0
    no_improve = 0
    s1_peak_vram_alloc_mb = 0.0
    s1_peak_vram_res_mb = 0.0
    s1_cache_device = "n/a"

    t_s1 = time.perf_counter()
    run_projector_warmup(model, train_s1_loader, s1, num_classes, dev, use_amp, amp_dt)

    multi_supcon = MultiExitSupConLoss(sorted_exits, temperature=s1.temperature, base_temperature=s1.base_temperature)
    single_supcon = SupConLoss(temperature=s1.temperature, base_temperature=s1.base_temperature)

    for ep in range(1, int(s1.epochs) + 1):
        t_ep = time.perf_counter()
        if hasattr(train_s1_loader, "batch_sampler") and hasattr(train_s1_loader.batch_sampler, "set_epoch"):
            train_s1_loader.batch_sampler.set_epoch(ep - 1)
        epoch_batches = list(train_s1_loader)

        reset_cuda_peak(dev)
        ep_meta: Dict[str, Any] = {}
        if strategy == "bp":
            assert bp_opt is not None and bp_sched is not None
            ep_losses = train_stage1_epoch_bp(
                model, epoch_batches, bp_opt, bp_sched, scaler, bp_params,
                multi_supcon, s1, num_classes, dev, use_amp, amp_dt,
            )
        elif strategy == "ep_rec":
            ep_losses = train_stage1_epoch_ep_rec(
                model, epoch_batches, group_specs, group_opts, group_scheds, group_params_map,
                scaler, single_supcon, s1, num_classes, dev, use_amp, amp_dt, epoch_meta=ep_meta,
            )
        elif strategy == "ep_norec":
            ep_losses = train_stage1_epoch_ep_norec(
                model, epoch_batches, group_specs, group_opts, group_scheds, group_params_map,
                scaler, single_supcon, s1, num_classes, dev, use_amp, amp_dt, epoch_meta=ep_meta,
            )
        elif strategy == "batch_rec":
            ep_losses = train_stage1_epoch_batch_rec(
                model, epoch_batches, group_specs, group_opts, group_scheds, group_params_map,
                scaler, single_supcon, s1, num_classes, dev, use_amp, amp_dt, epoch_meta=ep_meta,
            )
        else:
            ep_losses = train_stage1_epoch_batch_norec(
                model, epoch_batches, group_specs, group_opts, group_scheds, group_params_map,
                scaler, single_supcon, s1, num_classes, dev, use_amp, amp_dt, epoch_meta=ep_meta,
            )

        if "cache_device" in ep_meta:
            s1_cache_device = str(ep_meta["cache_device"])
        ep_vram_alloc_mb, ep_vram_res_mb = read_cuda_peak_mb(dev)
        s1_peak_vram_alloc_mb = max(s1_peak_vram_alloc_mb, ep_vram_alloc_mb)
        s1_peak_vram_res_mb = max(s1_peak_vram_res_mb, ep_vram_res_mb)

        del epoch_batches
        val_knn = evaluate_stage1_knn(model, train_clean_loader, val_clean_loader, sorted_exits, dev, use_amp, amp_dt)
        mean_loss = float(np.mean(list(ep_losses.values())))
        ep_sec = time.perf_counter() - t_ep

        improved = val_knn["score"] > best_s1_score + 1e-4
        if improved:
            best_s1_score = val_knn["score"]
            best_s1_epoch = ep
            no_improve = 0
            save_atomic(
                {"model_state_dict": model.state_dict(), "arch_meta": model.arch_meta(), "epoch": ep, "val_knn": val_knn},
                ckpt_s1_best,
            )
        else:
            no_improve += 1

        knn_str = " ".join(f"L{l}:{val_knn['per_exit_knn_acc'][l]:.1f}%" for l in sorted_exits)
        mark = " *BEST*" if improved else ""
        print(
            f"  [S1:{strategy} Ep {ep:02d}/{s1.epochs}] Loss={mean_loss:.4f} | "
            f"ValKNN({knn_str}) Score={val_knn['score']:.2f}% | "
            f"VRAM={ep_vram_alloc_mb / 1024.0:.2f}GB | {ep_sec:.1f}s{mark}"
        )
        if s1.early_stopping_patience > 0 and no_improve >= int(s1.early_stopping_patience):
            print(f"[DIC:{strategy}] Early stopped Stage 1 at epoch {ep} (patience={s1.early_stopping_patience}).")
            break

    s1_elapsed = time.perf_counter() - t_s1
    if dev.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    if ckpt_s1_best.exists():
        best_s1_blob = torch.load(ckpt_s1_best, map_location=dev, weights_only=False)
        model.load_state_dict(best_s1_blob["model_state_dict"], strict=False)
        print(f"[DIC:{strategy}] Loaded Stage 1 best checkpoint (epoch {best_s1_epoch}, score={best_s1_score:.2f}%).")

    s2_res = run_stage2_cached(model, train_clean_loader, val_clean_loader, s2, seed, dev, use_amp, amp_dt)

    model.strip_projection_heads()
    deploy_blob = {
        "model_state_dict": model.inference_state_dict(),
        "arch_meta": model.arch_meta(),
        "strategy": strategy,
        "stage1_best_epoch": best_s1_epoch,
        "stage1_best_knn_score": best_s1_score,
        "stage2_per_exit_val": s2_res["per_exit_best"],
    }
    save_atomic(deploy_blob, best_model_file)

    overall_peak_vram_alloc_mb = max(s1_peak_vram_alloc_mb, float(s2_res["peak_vram_alloc_mb"]))
    overall_peak_vram_res_mb = max(s1_peak_vram_res_mb, float(s2_res["peak_vram_res_mb"]))
    print(
        f"[Mem:{strategy}] S1 Peak VRAM={s1_peak_vram_alloc_mb / 1024.0:.2f}GB (Res={s1_peak_vram_res_mb / 1024.0:.2f}GB, cache={s1_cache_device}) | "
        f"S2 Peak VRAM={s2_res['peak_vram_alloc_mb'] / 1024.0:.2f}GB"
    )

    summary: Dict[str, Any] = {
        "model_type": "dic",
        "strategy": strategy,
        "stage1_exit_layers": list(sorted_exits),
        "stage2_exit_layers": s2_res["stage2_layers"],
        "arch_meta": model.arch_meta(),
        "stage1_best_epoch": best_s1_epoch,
        "stage1_best_knn_score": round(best_s1_score, 4),
        "stage1_elapsed_sec": round(s1_elapsed, 2),
        "stage1_cache_device": s1_cache_device,
        "stage1_peak_vram_alloc_mb": round(s1_peak_vram_alloc_mb, 2),
        "stage1_peak_vram_res_mb": round(s1_peak_vram_res_mb, 2),
        "stage2_elapsed_sec": s2_res["elapsed_sec"],
        "stage2_peak_vram_alloc_mb": s2_res["peak_vram_alloc_mb"],
        "stage2_peak_vram_res_mb": s2_res["peak_vram_res_mb"],
        "peak_vram_alloc_mb": round(overall_peak_vram_alloc_mb, 2),
        "peak_vram_res_mb": round(overall_peak_vram_res_mb, 2),
        "stage2_per_exit_val": s2_res["per_exit_best"],
        "best_checkpoint": str(best_model_file),
    }
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
