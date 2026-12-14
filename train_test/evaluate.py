from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax as np_softmax
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold, StratifiedKFold
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_processing.data_processing import MultimodalCollator, RVLCDIPCachedDataset
from model.DIC import DIC
from model.modules.ee_modules import (
    TemperatureScaler,
    entropy,
    max_confidence,
    top12_margin,
)
from utils.metrics import (
    compute_classification_metrics,
    compute_efficiency_metrics,
    compute_subgraph_param_ratios,
    compute_true_flops_ratios,
)


def build_cached_eval_loader(
    data_dir: Union[str, Path],
    split: str = "test",
    batch_size: int = 16,
    num_workers: int = 0,
    max_length: int = 512,
    preload_images: bool = True,
    config_dir: Optional[Union[str, Path]] = None,
) -> DataLoader:
    ds = RVLCDIPCachedDataset(
        data_dir=data_dir,
        split=split,
        transform=None,
        is_contrastive=False,
        preload_images=preload_images,
    )
    collator = MultimodalCollator(config_dir=config_dir, max_length=max_length, token_mask_prob=0.0)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def load_model_for_evaluation(
    checkpoint_path: Optional[Union[str, Path]] = None,
    num_classes: int = 16,
    exit_layers: Optional[Sequence[int]] = None,
    device: Optional[Union[str, torch.device]] = None,
    config_dir: Optional[Union[str, Path]] = None,
    pretrained_dir: Optional[Union[str, Path]] = None,
) -> Tuple[nn.Module, str, Tuple[int, ...]]:
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    raw_ckpt: Any = None
    state_dict: Optional[Dict[str, torch.Tensor]] = None
    arch_meta: Dict[str, Any] = {}

    if checkpoint_path is not None and Path(checkpoint_path).exists():
        raw_ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
        if isinstance(raw_ckpt, dict):
            arch_meta = dict(raw_ckpt.get("arch_meta", {}))
            state_dict = raw_ckpt.get("model_state_dict") or raw_ckpt.get("state_dict") or raw_ckpt
        else:
            state_dict = raw_ckpt

    resolved_type = "dic"

    n_cls = int(arch_meta.get("num_classes", raw_ckpt.get("num_classes", num_classes) if isinstance(raw_ckpt, dict) else num_classes))
    if exit_layers is not None:
        resolved_exits = tuple(sorted(int(l) for l in exit_layers))
    elif "exit_layers" in arch_meta:
        resolved_exits = tuple(sorted(int(l) for l in arch_meta["exit_layers"]))
    else:
        resolved_exits = (1, 4, 8, 10, 12)

    model: nn.Module = DIC(
        num_classes=n_cls,
        exit_layers=resolved_exits,
        dropout_prob=float(arch_meta.get("dropout_prob", 0.25)),
        projection_dim=int(arch_meta.get("projection_dim", 128)),
        projection_hidden_dim=int(arch_meta.get("projection_hidden_dim", 768)),
        config_dir=config_dir,
        checkpoint_dir=pretrained_dir,
        include_projectors=False,
    )

    if state_dict is not None:
        model.load_state_dict(state_dict, strict=False)
    model = model.to(dev)
    model.eval()
    return model, resolved_type, resolved_exits


def score_criterion(logits: torch.Tensor, criterion: str) -> torch.Tensor:
    if criterion == "max_confidence":
        return max_confidence(logits)
    if criterion == "top12_margin":
        return top12_margin(logits)
    if criterion == "entropy":
        return entropy(logits)
    raise ValueError(f"Unsupported criterion: {criterion}")


def fit_cumulative_fusion_weights(
    val_logits_cal: Dict[int, torch.Tensor],
    val_labels: torch.Tensor,
    exit_layers: Sequence[int],
) -> Dict[int, List[float]]:
    exits = sorted(int(l) for l in exit_layers)
    y = val_labels.detach().cpu().numpy().reshape(-1).astype(np.int64)
    probs_list = [np_softmax(val_logits_cal[l].detach().cpu().numpy().astype(np.float64), axis=-1) for l in exits]
    cls_idx = np.arange(probs_list[0].shape[-1])
    weights_map: Dict[int, List[float]] = {}

    for k, layer in enumerate(exits):
        if k == 0:
            weights_map[layer] = [1.0]
            continue

        stack_p = np.stack(probs_list[: k + 1], axis=0)
        standalone_w = np.zeros(k + 1, dtype=np.float64)
        standalone_w[-1] = 1.0
        base_nll = float(log_loss(y, np.clip(probs_list[k], 1e-12, 1.0), labels=cls_idx))

        def fusion_nll(w: np.ndarray) -> float:
            w_norm = np.clip(w, 0.0, 1.0)
            s = float(np.sum(w_norm))
            w_norm = w_norm / s if s > 0.0 else standalone_w
            fused = np.tensordot(w_norm, stack_p, axes=(0, 0))
            return float(log_loss(y, np.clip(fused, 1e-12, 1.0), labels=cls_idx))

        w0 = np.full(k + 1, 0.2 / float(k), dtype=np.float64)
        w0[-1] = 0.8
        res = minimize(
            fusion_nll,
            x0=w0,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * (k + 1),
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0}],
            options={"maxiter": 100, "ftol": 1e-6},
        )
        if res.success and float(res.fun) < base_nll - 1e-4:
            w_opt = np.clip(res.x, 0.0, 1.0)
            w_opt = w_opt / max(float(np.sum(w_opt)), 1e-12)
            weights_map[layer] = [round(float(x), 5) for x in w_opt]
        else:
            weights_map[layer] = [float(x) for x in standalone_w]

    return weights_map


def build_cumulative_fused_logits(
    logits_cal: Dict[int, torch.Tensor],
    fusion_weights: Dict[int, Sequence[float]],
    exit_layers: Sequence[int],
) -> Dict[int, torch.Tensor]:
    exits = sorted(int(l) for l in exit_layers)
    probs = [F.softmax(logits_cal[l].float(), dim=-1) for l in exits]
    fused_logits: Dict[int, torch.Tensor] = {}
    for k, layer in enumerate(exits):
        w_seq = fusion_weights[layer]
        p_fused = sum(float(w) * probs[j] for j, w in enumerate(w_seq))
        fused_logits[layer] = torch.log(p_fused.clamp(min=1e-12))
    return fused_logits


class EarlyExitEvaluator:

    def __init__(
        self,
        model: nn.Module,
        exit_layers: Sequence[int] = (1, 4, 8, 10, 12),
        device: Optional[Union[str, torch.device]] = None,
        use_amp: bool = True,
    ) -> None:
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.model.eval()
        self.exit_layers = tuple(sorted(int(l) for l in exit_layers))
        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self.amp_dtype = (
            torch.bfloat16 if (self.use_amp and torch.cuda.is_bf16_supported())
            else (torch.float16 if self.use_amp else torch.float32)
        )
        self.param_ratios = compute_subgraph_param_ratios(self.model, self.exit_layers)
        self.flops_ratios = compute_true_flops_ratios(self.exit_layers)

    @torch.no_grad()
    def collect_all_logits(self, dataloader: Any) -> Tuple[Dict[int, torch.Tensor], torch.Tensor]:
        self.model.eval()
        buf: Dict[int, List[torch.Tensor]] = {l: [] for l in self.exit_layers}
        ys: List[torch.Tensor] = []
        for batch in dataloader:
            ys.append(batch["labels"].detach().cpu().long())
            inp = {
                "input_ids": batch["input_ids"].to(self.device, non_blocking=True),
                "bbox": batch["bbox"].to(self.device, non_blocking=True),
                "pixel_values": batch["pixel_values"].to(self.device, non_blocking=True),
            }
            if batch.get("attention_mask") is not None:
                inp["attention_mask"] = batch["attention_mask"].to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                out = self.model(**inp, compute_projections=False, compute_logits=True)
                for l in self.exit_layers:
                    buf[l].append(out.logits_dict[l].detach().float().cpu())

        return {l: torch.cat(buf[l], dim=0) for l in self.exit_layers}, torch.cat(ys, dim=0)

    def fit_temperature_scaling(self, val_logits: Dict[int, torch.Tensor], val_labels: torch.Tensor) -> Dict[int, float]:
        return {l: float(TemperatureScaler().fit(val_labels, val_logits[l])) for l in self.exit_layers}

    def apply_temperature_scaling(self, logits_dict: Dict[int, torch.Tensor], temperatures: Dict[int, float]) -> Dict[int, torch.Tensor]:
        return {l: logits_dict[l] / float(temperatures.get(l, 1.0)) for l in self.exit_layers}

    def evaluate_static_exits(
        self,
        all_logits: Dict[int, torch.Tensor],
        labels: torch.Tensor,
    ) -> Dict[int, Dict[str, float]]:
        results: Dict[int, Dict[str, float]] = {}
        for l in self.exit_layers:
            m = compute_classification_metrics(labels, all_logits[l])
            m["param_ratio"] = float(self.param_ratios.get(l, 1.0))
            m["flops_ratio"] = float(self.flops_ratios.get(l, 1.0))
            results[l] = m
        return results

    def evaluate_adaptive_inference(
        self,
        all_logits: Dict[int, torch.Tensor],
        labels: torch.Tensor,
        criterion: str = "max_confidence",
        threshold: float = 0.8,
        exit_thresholds: Optional[Dict[int, float]] = None,
    ) -> Dict[str, Any]:
        exits = self.exit_layers
        n = int(labels.size(0))
        num_cls = int(all_logits[exits[0]].size(-1))
        dev = all_logits[exits[0]].device

        sel_logits = torch.zeros((n, num_cls), dtype=torch.float32, device=dev)
        exit_at = torch.zeros(n, dtype=torch.long, device=dev)
        exited = torch.zeros(n, dtype=torch.bool, device=dev)
        used_thr: Dict[int, float] = {}

        for l in exits:
            active = ~exited
            if not active.any():
                break
            lg = all_logits[l][active]
            tau = float(exit_thresholds[l]) if (exit_thresholds is not None and l in exit_thresholds) else float(threshold)
            used_thr[l] = tau
            if l == exits[-1]:
                stop = torch.ones(lg.size(0), dtype=torch.bool, device=dev)
            else:
                sc = score_criterion(lg, criterion)
                stop = (sc <= tau) if criterion == "entropy" else (sc >= tau)

            act_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
            hit_idx = act_idx[stop]
            if hit_idx.numel() > 0:
                sel_logits[hit_idx] = lg[stop].float()
                exit_at[hit_idx] = l
                exited[hit_idx] = True

        cls_m = compute_classification_metrics(labels, sel_logits)
        dist = {l: float((exit_at == l).sum().item() / max(1, n) * 100.0) for l in exits}
        eff_m = compute_efficiency_metrics(dist, exits, self.param_ratios)
        return {
            "adaptive_accuracy": cls_m["accuracy"],
            "accuracy_01": cls_m["accuracy_01"],
            "f1_macro": cls_m["f1_macro"],
            "f1_micro": cls_m["f1_micro"],
            "ece": cls_m["ece"],
            "nll": cls_m["nll"],
            "brier": cls_m["brier"],
            "aurc": cls_m["aurc"],
            **eff_m,
            "exit_distribution": {str(k): round(v, 3) for k, v in dist.items()},
            "exit_thresholds": {str(k): round(v, 5) for k, v in used_thr.items()},
        }

    def tune_cv_monotonic_thresholds(
        self,
        val_logits: Dict[int, torch.Tensor],
        val_labels: torch.Tensor,
        criterion: str = "max_confidence",
        deltas: Sequence[float] = (0.0, 0.005, 0.01, 0.02),
        n_folds: int = 5,
        z_lcb: float = 1.0,
        seed: int = 42,
    ) -> Dict[str, Dict[str, Any]]:
        exits = list(self.exit_layers)
        final_l = exits[-1]
        is_ent = criterion == "entropy"
        if len(exits) <= 1:
            return {
                f"delta_{d:.3f}": {"thresholds": {final_l: 1e6 if is_ent else 0.0}, "feasible": True}
                for d in deltas
            }

        early = exits[:-1]
        m = len(early)
        y_np = val_labels.detach().cpu().numpy().reshape(-1).astype(np.int64)
        n = int(y_np.size)

        _, counts = np.unique(y_np, return_counts=True)
        min_cnt = int(counts.min()) if counts.size > 0 else 0
        if min_cnt >= 2 and n >= 4:
            k_folds = min(int(n_folds), min_cnt)
            splits = [va for _, va in StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed).split(np.zeros(n), y_np)]
        elif n >= 4:
            k_folds = min(int(n_folds), n // 2)
            splits = [va for _, va in KFold(n_splits=k_folds, shuffle=True, random_state=seed).split(np.zeros(n))]
        else:
            splits = [np.arange(n, dtype=np.int64)]

        fold_indices = [torch.as_tensor(f, dtype=torch.long) for f in splits]
        k_eff = len(fold_indices)

        scores = torch.stack([score_criterion(val_logits[l], criterion).detach().float().cpu() for l in early], dim=0)
        correct = torch.stack(
            [(torch.argmax(val_logits[l].detach().cpu(), dim=-1) == torch.as_tensor(y_np)) for l in exits],
            dim=0,
        ).float()
        layer_t = torch.tensor([float(l) for l in exits], dtype=torch.float32)

        full_fold_accs = [float(correct[-1, fi].mean().item()) for fi in fold_indices]
        target_acc = float(np.mean(full_fold_accs))

        if criterion == "max_confidence":
            grid = [0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95, 0.97, 0.99, 1.01]
        elif criterion == "top12_margin":
            grid = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.01]
        else:
            grid = [-0.01, 0.0, 0.05, 0.15, 0.25, 0.40, 0.60, 0.80, 1.00, 1.25, 1.50, 2.00, 2.50]

        def eval_batch(vecs: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            b_sz = int(vecs.shape[0])
            tau = vecs.unsqueeze(-1)
            cond = (scores.unsqueeze(0) <= tau) if is_ent else (scores.unsqueeze(0) >= tau)
            tail = torch.ones((b_sz, 1, n), dtype=torch.bool)
            first_idx = torch.argmax(torch.cat([cond, tail], dim=1).to(torch.int64), dim=1)
            idx_n = torch.arange(n, dtype=torch.long).unsqueeze(0).expand(b_sz, n)
            corr_b = correct[first_idx, idx_n]
            avg_l = layer_t[first_idx].mean(dim=1).numpy()

            fold_accs = torch.stack([corr_b[:, fi].mean(dim=1) for fi in fold_indices], dim=1).numpy()
            cv_mean = fold_accs.mean(axis=1)
            cv_se = (fold_accs.std(axis=1, ddof=1) / math.sqrt(k_eff)) if k_eff > 1 else np.zeros(b_sz)
            return cv_mean, cv_se, avg_l

        if is_ent:
            combos = list(itertools.combinations_with_replacement(grid, m))
        else:
            combos = list(itertools.combinations_with_replacement(list(reversed(grid)), m))
        all_vecs = torch.tensor(combos, dtype=torch.float32)
        cv_means_l, cv_ses_l, avg_ls_l = [], [], []
        for s in range(0, len(combos), 4096):
            cm, cs, al = eval_batch(all_vecs[s : s + 4096])
            cv_means_l.append(cm)
            cv_ses_l.append(cs)
            avg_ls_l.append(al)
        cv_mean_all = np.concatenate(cv_means_l)
        cv_se_all = np.concatenate(cv_ses_l)
        avg_l_all = np.concatenate(avg_ls_l)
        lcb_all = cv_mean_all - float(z_lcb) * cv_se_all

        results: Dict[str, Dict[str, Any]] = {}
        for d in deltas:
            req = target_acc - float(d) - 1e-9
            feas = lcb_all >= req
            if np.any(feas):
                idxs = np.where(feas)[0]
                best_i = idxs[np.lexsort((-cv_mean_all[idxs], avg_l_all[idxs]))[0]]
            else:
                best_i = int(np.lexsort((avg_l_all, -lcb_all))[0])
            vec = combos[int(best_i)]
            thr_map = {early[j]: float(vec[j]) for j in range(m)}
            thr_map[final_l] = 1e6 if is_ent else 0.0
            results[f"delta_{d:.3f}"] = {
                "thresholds": thr_map,
                "feasible": bool(feas[best_i]),
                "val_cv_mean_acc": round(float(cv_mean_all[best_i] * 100.0), 3),
                "val_cv_lcb_acc": round(float(lcb_all[best_i] * 100.0), 3),
                "val_avg_exit_layer": round(float(avg_l_all[best_i]), 3),
                "val_target_full_acc": round(float(target_acc * 100.0), 3),
            }
        return results

    def run_full_evaluation(
        self,
        test_loader: Any,
        val_loader: Optional[Any] = None,
        output_dir: Optional[Union[str, Path]] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        test_logits, test_labels = self.collect_all_logits(test_loader)
        val_logits: Optional[Dict[int, torch.Tensor]] = None
        val_labels: Optional[torch.Tensor] = None
        if val_loader is not None:
            val_logits, val_labels = self.collect_all_logits(val_loader)

        report: Dict[str, Any] = {
            "exit_layers": list(self.exit_layers),
            "num_test_samples": int(test_labels.numel()),
            "num_val_samples": int(val_labels.numel()) if val_labels is not None else 0,
            "param_ratios": {str(k): round(v, 5) for k, v in self.param_ratios.items()},
            "flops_ratios": {str(k): round(v, 5) for k, v in self.flops_ratios.items()},
        }

        uncal_static = self.evaluate_static_exits(test_logits, test_labels)
        report["uncalibrated"] = {
            "static": {str(k): v for k, v in uncal_static.items()},
        }

        if val_logits is not None and val_labels is not None:
            temps = self.fit_temperature_scaling(val_logits, val_labels)
            val_cal = self.apply_temperature_scaling(val_logits, temps)
            test_cal = self.apply_temperature_scaling(test_logits, temps)

            cal_static = self.evaluate_static_exits(test_cal, test_labels)

            fusion_w = fit_cumulative_fusion_weights(val_cal, val_labels, self.exit_layers)
            val_fused = build_cumulative_fused_logits(val_cal, fusion_w, self.exit_layers)
            test_fused = build_cumulative_fused_logits(test_cal, fusion_w, self.exit_layers)
            fused_static = self.evaluate_static_exits(test_fused, test_labels)

            def eval_cv5(v_lg: Dict[int, torch.Tensor], t_lg: Dict[int, torch.Tensor], crit: str) -> Dict[str, Any]:
                tuned = self.tune_cv_monotonic_thresholds(v_lg, val_labels, criterion=crit, seed=seed)
                out_d: Dict[str, Any] = {}
                for k, info in tuned.items():
                    t_res = self.evaluate_adaptive_inference(t_lg, test_labels, criterion=crit, exit_thresholds=info["thresholds"])
                    out_d[k] = {"val": info, "test": t_res}
                return out_d

            cv5_msp = eval_cv5(val_cal, test_cal, "max_confidence")
            cv5_margin = eval_cv5(val_cal, test_cal, "top12_margin")
            cv5_fusion = eval_cv5(val_fused, test_fused, "max_confidence")

            report["calibrated"] = {
                "temperatures": {str(k): round(v, 5) for k, v in temps.items()},
                "static": {str(k): v for k, v in cal_static.items()},
                "cv5_monotonic_msp": cv5_msp,
                "cv5_monotonic_margin": cv5_margin,
                "cumulative_fusion": {
                    "weights": {str(k): v for k, v in fusion_w.items()},
                    "static": {str(k): v for k, v in fused_static.items()},
                    "cv5_monotonic_msp": cv5_fusion,
                },
            }

        if output_dir is not None:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            rep_file = out_path / "evaluation_report.json"
            rep_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
            report["report_path"] = str(rep_file)

        return report
