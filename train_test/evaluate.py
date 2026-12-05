"""
Anytime Early-Exiting Evaluation Pipeline for Document Image Classification (DIC).

Source:
    - Hamed et al. (ICDAR 2024, arXiv:2405.12705), Section 3.3 (Eq. 6-12) & Section 4
    - https://github.com/Jordy-VL/multi-modal-early-exit/blob/main/EE/eval.py
    - https://github.com/Jordy-VL/multi-modal-early-exit/blob/main/EE/policy.py
    - https://github.com/Jordy-VL/multi-modal-early-exit/blob/main/EE/analysis.py

Capabilities:
    1. Model-agnostic evaluation for `LayoutLMv3EEForSequenceClassification` (`exp1_hamed_ce`),
       `DICWithoutGroupwise` (`exp2_supcon`), and `DIC` (`groupwise`).
    2. Real multimodal cached-OCR evaluation (`RVLCDIPCachedDataset` + `MultimodalCollator`).
    3. Leakage-free Post-hoc Temperature Scaling (Eq. 7) fitted strictly on validation set.
    4. Exit policies: Global Thresholding (Eq. 8) & Accuracy-Calibration Heuristic (Eq. 10 & 12).
    5. Full metrics: Accuracy, Macro-F1, ECE, NLL, Brier, AURC, Params/Latency Reduction,
       Pareto frontier extraction, optional true wall-clock latency benchmark, JSON + plot export.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_processing.data_processing import MultimodalCollator, RVLCDIPCachedDataset
from model.DIC import DIC
from model.DIC_without_groupwise import DICWithoutGroupwise
from model.modules.ee_modules import (
    EarlyExitPolicy,
    ExitConfig,
    TemperatureScaler,
    entropy,
    max_confidence,
    top12_margin,
)
from model.modules.layoutlmv3 import LayoutLMv3EEForSequenceClassification
from utils.metrics import (
    compute_classification_metrics,
    compute_efficiency_metrics,
    compute_subgraph_param_ratios,
    extract_pareto_frontier,
)


def build_cached_eval_loader(
    data_dir: Union[str, Path],
    split: str = "test",
    batch_size: int = 1,
    num_workers: int = 0,
    max_samples: Optional[int] = None,
    max_length: int = 512,
) -> DataLoader:
    """
    Build a multimodal DataLoader reading real cached OCR words & bounding boxes
    (`ocr_cache/{split}.jsonl`). Fails explicitly if OCR cache is missing rather than
    silently substituting zero tokens.
    """
    ds = RVLCDIPCachedDataset(
        data_dir=data_dir,
        split=split,
        transform=None,
        is_contrastive=False,
        max_samples=max_samples,
    )
    collator = MultimodalCollator(max_length=max_length)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def parse_exit_thresholds(spec: Optional[str]) -> Optional[Dict[int, float]]:
    """Parse per-exit threshold specification from JSON or 'layer:tau,...' string."""
    if spec is None or not str(spec).strip():
        return None
    raw = str(spec).strip()
    if raw.startswith("{"):
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"--exit_thresholds JSON must be an object, got {type(parsed).__name__}")
        return {int(k): float(v) for k, v in parsed.items()}
    out: Dict[int, float] = {}
    for token in raw.split(","):
        part = token.strip()
        if not part:
            continue
        sep = ":" if ":" in part else ("=" if "=" in part else None)
        if sep is None:
            raise ValueError(f"Invalid --exit_thresholds entry '{part}'; expected 'layer:value' or JSON object.")
        k_str, v_str = part.split(sep, 1)
        out[int(k_str.strip())] = float(v_str.strip())
    return out or None


def _extract_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            return ckpt["model_state_dict"]
        if "state_dict" in ckpt:
            return ckpt["state_dict"]
    return ckpt


def load_model_for_evaluation(
    model_type: str = "auto",
    checkpoint_path: Optional[Union[str, Path]] = None,
    num_classes: int = 16,
    exit_layers: Sequence[int] = (0, 1, 4, 8, 10, 12),
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[nn.Module, str]:
    """
    Instantiate and optionally load checkpoint weights for `ee_hamed`, `dic`, or `dic_groupwise`.
    When `model_type='auto'`, detects architecture automatically from checkpoint keys.
    """
    sorted_exits = tuple(sorted(int(l) for l in exit_layers))
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

    state_dict: Optional[Dict[str, torch.Tensor]] = None
    ckpt_file = Path(checkpoint_path) if checkpoint_path else None
    if ckpt_file is not None and ckpt_file.exists():
        raw = torch.load(ckpt_file, map_location=dev, weights_only=False)
        state_dict = _extract_state_dict(raw)

    resolved_type = model_type.lower()
    if resolved_type == "auto":
        if state_dict is not None and any(k.startswith("layoutlmv3.") for k in state_dict.keys()):
            resolved_type = "ee_hamed"
        else:
            resolved_type = "dic"

    if resolved_type == "ee_hamed":
        if sorted_exits[-1] != 12:
            raise ValueError(f"ee_hamed requires final exit layer 12, got {sorted_exits}")
        early_spec: List[Union[str, int]] = ["text_visual_concat" if l == 0 else l for l in sorted_exits[:-1]]
        ee_cfg = ExitConfig(
            training_strategy="one_stage_subgraphs_weighted",
            inference_strategy="max_confidence",
            exits=early_spec,
            encoder_layer_strategy="ramp",
            exit_head_num_layers=2,
            enable_early_exit=False,
        )
        model: nn.Module = LayoutLMv3EEForSequenceClassification.from_local_checkpoint(
            num_labels=num_classes,
            ee_config=ee_cfg,
        )
    elif resolved_type == "dic_groupwise":
        model = DIC(num_classes=num_classes, exit_layers=sorted_exits)
    elif resolved_type == "dic":
        model = DICWithoutGroupwise(num_classes=num_classes, exit_layers=sorted_exits)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    if state_dict is not None:
        model.load_state_dict(state_dict, strict=False)
    model = model.to(dev)
    model.eval()
    return model, resolved_type


class EarlyExitEvaluator:
    def __init__(
        self,
        model: nn.Module,
        exit_layers: Sequence[int] = (0, 1, 4, 8, 10, 12),
        device: Optional[Union[str, torch.device]] = None,
        use_amp: bool = True,
    ) -> None:
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.model.eval()
        self.exit_layers = tuple(sorted(int(l) for l in exit_layers))
        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self.amp_dtype = (
            torch.bfloat16
            if (self.use_amp and torch.cuda.is_bf16_supported())
            else (torch.float16 if self.use_amp else torch.float32)
        )
        self.is_ee_hamed = isinstance(self.model, LayoutLMv3EEForSequenceClassification) or (
            hasattr(self.model, "layoutlmv3") and not hasattr(self.model, "exit_heads")
        )
        self.param_ratios = compute_subgraph_param_ratios(self.model, self.exit_layers)

    # ==========================================================================
    # 1. COLLECT LOGITS ACROSS ALL EXIT LAYERS
    # ==========================================================================

    @torch.no_grad()
    def collect_all_logits(self, dataloader: Any) -> Tuple[Dict[int, torch.Tensor], torch.Tensor]:
        """
        Collect logits for all configured exit layers on CPU (float32).
        Supports both `DICWithoutGroupwise`/`DIC` and `LayoutLMv3EEForSequenceClassification`.
        """
        self.model.eval()
        prev_ee_enabled = None
        if self.is_ee_hamed and hasattr(self.model, "set_early_exit_mode"):
            prev_ee_enabled = getattr(self.model.layoutlmv3, "enable_early_exit", False)
            self.model.set_early_exit_mode(enabled=False)

        logits_collector: Dict[int, List[torch.Tensor]] = {l: [] for l in self.exit_layers}
        labels_collector: List[torch.Tensor] = []

        try:
            for batch in dataloader:
                labels = batch["labels"]
                labels_collector.append(labels.detach().cpu().long())

                pixel_values = batch["pixel_values"].to(self.device, non_blocking=True)
                b = pixel_values.shape[0]
                if "input_ids" not in batch or "bbox" not in batch:
                    raise KeyError(
                        "Evaluation batch is missing OCR `input_ids`/`bbox`. "
                        "Use `build_cached_eval_loader` (RVLCDIPCachedDataset + MultimodalCollator)."
                    )
                input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                bbox = batch["bbox"].to(self.device, non_blocking=True)
                attention_mask = batch.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device, non_blocking=True)
                else:
                    attention_mask = torch.ones((b, input_ids.shape[1]), dtype=torch.long, device=self.device)

                with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                    if self.is_ee_hamed:
                        out = self.model(
                            input_ids=input_ids,
                            bbox=bbox,
                            pixel_values=pixel_values,
                            attention_mask=attention_mask,
                        )
                        for idx, l in enumerate(self.exit_layers[:-1]):
                            st = out.exit_states[idx]
                            lg = st[0] if isinstance(st, tuple) else st
                            logits_collector[l].append(lg.detach().float().cpu())
                        logits_collector[self.exit_layers[-1]].append(out.logits.detach().float().cpu())
                    else:
                        out = self.model(
                            input_ids=input_ids,
                            bbox=bbox,
                            pixel_values=pixel_values,
                            attention_mask=attention_mask,
                            compute_projections=False,
                            compute_logits=True,
                        )
                        for l in self.exit_layers:
                            logits_collector[l].append(out.logits_dict[l].detach().float().cpu())
        finally:
            if prev_ee_enabled is not None and hasattr(self.model, "set_early_exit_mode"):
                self.model.set_early_exit_mode(enabled=prev_ee_enabled)

        all_logits = {l: torch.cat(logits_collector[l], dim=0) for l in self.exit_layers}
        all_labels = torch.cat(labels_collector, dim=0)
        return all_logits, all_labels

    # ==========================================================================
    # 2. LEAKAGE-FREE POST-HOC CALIBRATION (EQ. 7) & HEURISTIC THRESHOLDS (EQ. 10, 12)
    # ==========================================================================

    def fit_temperature_scaling(
        self,
        val_logits: Dict[int, torch.Tensor],
        val_labels: torch.Tensor,
    ) -> Dict[int, float]:
        """Fit per-exit TemperatureScaler strictly on the validation set (Eq. 7)."""
        temperatures: Dict[int, float] = {}
        for l in self.exit_layers:
            scaler = TemperatureScaler()
            temperatures[l] = float(scaler.fit(val_labels, val_logits[l]))
        return temperatures

    def apply_temperature_scaling(
        self,
        logits_dict: Dict[int, torch.Tensor],
        temperatures: Dict[int, float],
    ) -> Dict[int, torch.Tensor]:
        """Scale logits per exit layer using pre-fitted validation temperatures."""
        return {l: logits_dict[l] / float(temperatures.get(l, 1.0)) for l in self.exit_layers}

    def compute_heuristic_thresholds_from_val(
        self,
        val_logits_calibrated: Dict[int, torch.Tensor],
        val_labels: torch.Tensor,
        epsilon: float = 0.1,
    ) -> Tuple[Dict[int, float], Dict[int, Dict[str, float]]]:
        """
        Compute per-exit Accuracy-Calibration Heuristic thresholds (Eq. 10 & Eq. 12)
        strictly from calibrated validation logits (no test-set leakage).
        """
        val_static = self.evaluate_static_exits(val_logits_calibrated, val_labels)
        accs = [val_static[l]["accuracy_01"] for l in self.exit_layers]
        eces = [val_static[l]["ece"] for l in self.exit_layers]
        tau_arr = EarlyExitPolicy.compute_heuristic_thresholds(
            accuracies=accs,
            eces=eces,
            epsilon=epsilon,
            exclude_final=True,
        )
        thresholds = {l: float(tau_arr[idx]) for idx, l in enumerate(self.exit_layers)}
        return thresholds, val_static

    # ==========================================================================
    # 3. STATIC PER-EXIT EVALUATION
    # ==========================================================================

    def evaluate_static_exits(
        self,
        all_logits: Dict[int, torch.Tensor],
        labels: torch.Tensor,
    ) -> Dict[int, Dict[str, float]]:
        results: Dict[int, Dict[str, float]] = {}
        for l in self.exit_layers:
            metrics = compute_classification_metrics(labels, all_logits[l])
            metrics["param_ratio"] = float(self.param_ratios.get(l, 1.0))
            results[l] = metrics
        return results

    # ==========================================================================
    # 4. ADAPTIVE EARLY-EXITING INFERENCE (GLOBAL & PER-EXIT/HEURISTIC)
    # ==========================================================================

    def evaluate_adaptive_inference(
        self,
        all_logits: Dict[int, torch.Tensor],
        labels: torch.Tensor,
        criterion: str = "max_confidence",
        threshold: float = 0.8,
        exit_thresholds: Optional[Dict[int, float]] = None,
    ) -> Dict[str, Any]:
        num_samples = labels.size(0)
        num_classes = all_logits[self.exit_layers[0]].size(-1)
        dev = all_logits[self.exit_layers[0]].device

        selected_logits = torch.zeros((num_samples, num_classes), dtype=torch.float32, device=dev)
        exit_at_layer = torch.zeros(num_samples, dtype=torch.long, device=dev)
        is_exited = torch.zeros(num_samples, dtype=torch.bool, device=dev)
        used_thresholds: Dict[int, float] = {}

        for l in self.exit_layers:
            active_mask = ~is_exited
            if not active_mask.any():
                break

            logits = all_logits[l][active_mask]
            tau = float(exit_thresholds[l]) if (exit_thresholds is not None and l in exit_thresholds) else float(threshold)
            used_thresholds[l] = tau

            if l == self.exit_layers[-1]:
                should_exit = torch.ones(logits.size(0), dtype=torch.bool, device=dev)
            else:
                if criterion == "max_confidence":
                    should_exit = max_confidence(logits) >= tau
                elif criterion == "entropy":
                    should_exit = entropy(logits) <= tau
                elif criterion == "top12_margin":
                    should_exit = top12_margin(logits) >= tau
                else:
                    raise ValueError(f"Không hỗ trợ criterion: {criterion}")

            active_indices = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            exited_indices = active_indices[should_exit]
            if exited_indices.numel() > 0:
                selected_logits[exited_indices] = logits[should_exit].float()
                exit_at_layer[exited_indices] = l
                is_exited[exited_indices] = True

        cls_metrics = compute_classification_metrics(labels, selected_logits)
        exit_distribution = {
            l: float((exit_at_layer == l).sum().item() / max(1, num_samples) * 100.0)
            for l in self.exit_layers
        }
        eff_metrics = compute_efficiency_metrics(
            exit_distribution_pct=exit_distribution,
            exit_layers=self.exit_layers,
            param_ratios=self.param_ratios,
        )

        return {
            "adaptive_accuracy": cls_metrics["accuracy"],
            "accuracy_01": cls_metrics["accuracy_01"],
            "f1_macro": cls_metrics["f1_macro"],
            "f1_micro": cls_metrics["f1_micro"],
            "ece": cls_metrics["ece"],
            "nll": cls_metrics["nll"],
            "brier": cls_metrics["brier"],
            "aurc": cls_metrics["aurc"],
            "avg_confidence": cls_metrics["avg_confidence"],
            "avg_entropy": cls_metrics["avg_entropy"],
            "avg_exit_layer": eff_metrics["avg_exit_layer"],
            "avg_exit_index": eff_metrics["avg_exit_index"],
            "relative_latency_reduction": eff_metrics["relative_latency_reduction"],
            "params_reduction": eff_metrics["params_reduction"],
            "compute_saved_percent": eff_metrics["compute_saved_percent"],
            "exit_distribution": exit_distribution,
            "exit_thresholds": used_thresholds,
        }

    # ==========================================================================
    # 5. THRESHOLD SWEEP (0.00 -> 1.00 STEP 0.05 PER HAMED ET AL. FIG. 3-4)
    # ==========================================================================

    def sweep_thresholds(
        self,
        all_logits: Dict[int, torch.Tensor],
        labels: torch.Tensor,
        criterion: str = "max_confidence",
        thresholds: Optional[Sequence[float]] = None,
    ) -> List[Dict[str, Any]]:
        if thresholds is None:
            if criterion == "entropy":
                thresholds = [round(float(x), 2) for x in np.linspace(0.05, 2.5, 20)]
            else:
                thresholds = [round(float(x), 2) for x in np.linspace(0.0, 1.0, 21)]

        sweep_results: List[Dict[str, Any]] = []
        for t in thresholds:
            res = self.evaluate_adaptive_inference(all_logits, labels, criterion=criterion, threshold=t)
            res["threshold"] = float(t)
            sweep_results.append(res)
        return sweep_results

    def tune_per_exit_thresholds_from_val(
        self,
        val_logits: Dict[int, torch.Tensor],
        val_labels: torch.Tensor,
        criterion: str = "max_confidence",
        min_params_saved: float = 0.0,
        candidate_grid: Optional[Sequence[float]] = None,
        n_rounds: int = 4,
        lower_bounds: Optional[Dict[int, float]] = None,
        max_avg_exit_layer: Optional[float] = None,
        search_mode: str = "coordinate",
        grid_step: float = 0.05,
    ) -> Tuple[Dict[int, float], Dict[str, Any]]:
        """
        Optimize per-exit thresholds strictly on validation logits via multi-start coordinate
        search or exhaustive Cartesian grid search to maximize adaptive accuracy subject to
        `min_params_saved`, `max_avg_exit_layer`, and optional per-exit `lower_bounds`.
        """
        exits = list(self.exit_layers)
        final_exit = exits[-1]
        is_entropy = criterion == "entropy"
        if len(exits) <= 1:
            single_thr = {final_exit: 1e6 if is_entropy else 0.0}
            return single_thr, self.evaluate_adaptive_inference(
                val_logits, val_labels, criterion=criterion, exit_thresholds=single_thr
            )

        early_exits = exits[:-1]
        n_early = len(early_exits)
        labels_cpu = val_labels.reshape(-1).cpu().long()
        n_samples = int(labels_cpu.numel())
        idx_ar = torch.arange(n_samples, dtype=torch.long)

        def _score_fn(x: torch.Tensor) -> torch.Tensor:
            if criterion == "max_confidence":
                return max_confidence(x)
            if criterion == "entropy":
                return entropy(x)
            if criterion == "top12_margin":
                return top12_margin(x)
            raise ValueError(f"Unsupported criterion: {criterion}")

        score_mat = torch.stack([_score_fn(val_logits[l]).detach().float().cpu() for l in early_exits], dim=0)
        correct_mat = torch.stack(
            [(torch.argmax(val_logits[l].detach().cpu(), dim=-1) == labels_cpu) for l in exits],
            dim=0,
        )
        ratio_tensor = torch.tensor([float(self.param_ratios.get(l, 1.0)) for l in exits], dtype=torch.float32)
        layer_tensor = torch.tensor([float(l) for l in exits], dtype=torch.float32)
        true_tail = torch.ones((1, n_samples), dtype=torch.bool)

        if candidate_grid is not None:
            base_grid = [float(v) for v in candidate_grid]
        elif is_entropy:
            base_grid = [0.0, 0.05, 0.15, 0.25, 0.40, 0.60, 0.80, 1.00, 1.25, 1.50, 2.00, 2.50]
        else:
            step = max(1e-3, float(grid_step))
            if lower_bounds is not None or search_mode == "exhaustive":
                n_pts = max(1, int(round(1.0 / step)))
                base_grid = [round(min(1.0, i * step), 6) for i in range(1, n_pts + 1)]
                if base_grid[-1] < 1.0:
                    base_grid.append(1.0)
            else:
                base_grid = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99, 1.01]

        per_exit_grids: List[List[float]] = []
        for l in early_exits:
            if lower_bounds is not None and l in lower_bounds and not is_entropy:
                lb = max(0.0, min(1.0, float(lower_bounds[l])))
                step = max(1e-3, float(grid_step))
                pts = [round(lb, 6)]
                k_start = int(math.floor(lb / step)) + 1
                val = round(k_start * step, 6)
                while val < 1.0 - 1e-7:
                    if val > lb + 1e-7:
                        pts.append(val)
                    k_start += 1
                    val = round(k_start * step, 6)
                if pts[-1] < 1.0 - 1e-7:
                    pts.append(1.0)
                per_exit_grids.append(pts)
            elif lower_bounds is not None and l in lower_bounds and is_entropy:
                lb = float(lower_bounds[l])
                pts = [v for v in base_grid if v + 1e-9 >= lb]
                if not pts:
                    pts = [lb]
                per_exit_grids.append(pts)
            else:
                per_exit_grids.append(list(base_grid))

        def _is_feasible(avg_l: float, params_saved_pct: float) -> bool:
            ok_params = params_saved_pct + 1e-9 >= float(min_params_saved)
            ok_avg_l = True if max_avg_exit_layer is None else (avg_l <= float(max_avg_exit_layer) + 1e-9)
            return bool(ok_params and ok_avg_l)

        def _score_tuple(acc_01: float, avg_l: float, params_saved_pct: float) -> Tuple[int, float, float, float]:
            feasible = 1 if _is_feasible(avg_l, params_saved_pct) else 0
            if feasible:
                return (1, round(acc_01, 8), round(-avg_l, 6), round(params_saved_pct, 6))
            return (0, round(-avg_l, 6), round(params_saved_pct, 6), round(acc_01, 8))

        def _eval_vec(vec: Sequence[float]) -> Tuple[Tuple[int, float, float, float], float, float, float]:
            tau_t = torch.tensor(vec, dtype=torch.float32).unsqueeze(1)
            cond_early = (score_mat <= tau_t) if is_entropy else (score_mat >= tau_t)
            cond_all = torch.cat([cond_early, true_tail], dim=0)
            first_idx = torch.argmax(cond_all.to(torch.int64), dim=0)
            acc_01 = float(correct_mat[first_idx, idx_ar].float().mean().item())
            params_saved_pct = float((1.0 - ratio_tensor[first_idx].mean().item()) * 100.0)
            avg_l = float(layer_tensor[first_idx].mean().item())
            return _score_tuple(acc_01, avg_l, params_saved_pct), acc_01, params_saved_pct, avg_l

        mode_norm = str(search_mode).lower().strip()
        if mode_norm not in ("coordinate", "exhaustive"):
            raise ValueError(f"Unsupported per-exit search_mode: {search_mode}")

        global_best_vec: List[float] = [g[0] for g in per_exit_grids]
        global_best_obj = _eval_vec(global_best_vec)[0]

        if mode_norm == "exhaustive":
            total_combos = 1
            for g in per_exit_grids:
                total_combos *= len(g)
            if total_combos > 500_000:
                raise ValueError(
                    f"Exhaustive per-exit grid has {total_combos} combinations (> 500,000 limit). "
                    "Increase --per_exit_grid_step or raise --per_exit_lower_bounds."
                )
            grid_tensors = [torch.tensor(g, dtype=torch.float32) for g in per_exit_grids]
            mesh = torch.meshgrid(*grid_tensors, indexing="ij")
            all_combos = torch.stack([m.reshape(-1) for m in mesh], dim=1)
            chunk_size = 4096
            true_tail_chunk_base = torch.ones((1, 1, n_samples), dtype=torch.bool)
            for s_idx in range(0, int(all_combos.size(0)), chunk_size):
                c_vec = all_combos[s_idx : s_idx + chunk_size]
                c_tau = c_vec.unsqueeze(-1)
                cond_early = (score_mat.unsqueeze(0) <= c_tau) if is_entropy else (score_mat.unsqueeze(0) >= c_tau)
                tail_rep = true_tail_chunk_base.expand(int(c_vec.size(0)), 1, n_samples)
                cond_all = torch.cat([cond_early, tail_rep], dim=1)
                first_idx = torch.argmax(cond_all.to(torch.int64), dim=1)
                accs = correct_mat[first_idx, idx_ar.unsqueeze(0)].float().mean(dim=1)
                params_saved = (1.0 - ratio_tensor[first_idx].mean(dim=1)) * 100.0
                avg_ls = layer_tensor[first_idx].mean(dim=1)

                feas_mask = params_saved + 1e-9 >= float(min_params_saved)
                if max_avg_exit_layer is not None:
                    feas_mask = feas_mask & (avg_ls <= float(max_avg_exit_layer) + 1e-9)

                if feas_mask.any():
                    cand_indices = torch.nonzero(feas_mask, as_tuple=False).squeeze(-1).tolist()
                else:
                    cand_indices = list(range(int(c_vec.size(0))))

                for j in cand_indices:
                    cand_obj = _score_tuple(
                        float(accs[j].item()),
                        float(avg_ls[j].item()),
                        float(params_saved[j].item()),
                    )
                    if cand_obj > global_best_obj:
                        global_best_obj = cand_obj
                        global_best_vec = [round(float(x), 6) for x in c_vec[j].tolist()]
        else:
            best_uni = [max(per_exit_grids[i][0], min(per_exit_grids[i][-1], v)) for i, v in enumerate([per_exit_grids[0][0]] * n_early)]
            best_uni_obj = _eval_vec(best_uni)[0]
            for v in base_grid:
                cand = [min(per_exit_grids[i], key=lambda gv: abs(gv - v)) for i in range(n_early)]
                obj = _eval_vec(cand)[0]
                if obj > best_uni_obj:
                    best_uni_obj = obj
                    best_uni = cand

            if is_entropy:
                raw_starts: List[List[float]] = [
                    best_uni,
                    [0.15 if i <= 1 else 0.60 for i in range(n_early)],
                    [0.80] * n_early,
                    [0.0 if i < max(1, n_early // 2) else 0.80 for i in range(n_early)],
                ]
            else:
                raw_starts = [
                    best_uni,
                    [0.95 if i == 0 else (0.85 if i == 1 else 0.65) for i in range(n_early)],
                    [0.70] * n_early,
                    [1.0 if i < max(1, n_early // 2) else 0.60 for i in range(n_early)],
                ]
            starts = [
                [min(per_exit_grids[i], key=lambda gv: abs(gv - st[i])) for i in range(n_early)]
                for st in raw_starts
            ]

            global_best_vec = list(best_uni)
            global_best_obj = best_uni_obj

            for init_vec in starts:
                cur = list(init_vec)
                cur_obj = _eval_vec(cur)[0]
                for rnd in range(max(1, int(n_rounds))):
                    changed = False
                    order = list(range(n_early)) if rnd % 2 == 0 else list(reversed(range(n_early)))
                    for pos in order:
                        best_val = cur[pos]
                        best_local_obj = cur_obj
                        for v in per_exit_grids[pos]:
                            trial = list(cur)
                            trial[pos] = v
                            obj = _eval_vec(trial)[0]
                            if obj > best_local_obj:
                                best_local_obj = obj
                                best_val = v
                        if best_local_obj > cur_obj:
                            cur[pos] = best_val
                            cur_obj = best_local_obj
                            changed = True
                    if not changed:
                        break
                if cur_obj > global_best_obj:
                    global_best_obj = cur_obj
                    global_best_vec = list(cur)

        best_thresholds: Dict[int, float] = {l: float(global_best_vec[i]) for i, l in enumerate(early_exits)}
        best_thresholds[final_exit] = 1e6 if is_entropy else 0.0
        val_metrics = self.evaluate_adaptive_inference(
            val_logits, val_labels, criterion=criterion, exit_thresholds=best_thresholds
        )
        val_metrics["feasible_constraint"] = bool(global_best_obj[0] == 1)
        return best_thresholds, val_metrics

    # ==========================================================================
    # 6. TRUE WALL-CLOCK EARLY-EXIT LATENCY BENCHMARK (BATCH SIZE = 1)
    # ==========================================================================

    @torch.no_grad()
    def benchmark_true_early_exit_latency(
        self,
        dataloader: Any,
        criterion: str = "max_confidence",
        threshold: float = 0.8,
        exit_thresholds: Optional[Dict[int, float]] = None,
        temperatures: Optional[Dict[int, float]] = None,
        max_samples: Optional[int] = None,
        warmup_samples: int = 3,
        benchmark_vanilla: bool = True,
        vanilla_backbone_name: str = "microsoft/layoutlmv3-base",
        num_classes: int = 16,
    ) -> Dict[str, Any]:
        """
        Benchmark real wall-clock inference latency (ms/sample) comparing:
          1. Vanilla `LayoutLMv3ForSequenceClassification` (no early-exit heads, optional),
          2. Full 12-layer forward of the trained EE model (`enable_early_exit=False`),
          3. True Anytime Early Exit stopping intermediate Transformer layers.

        When `max_samples` is None, benchmarks across the entire dataloader (e.g. all 400 test samples).
        """
        self.model.eval()
        samples: List[Dict[str, torch.Tensor]] = []
        for batch in dataloader:
            bs = batch["pixel_values"].shape[0]
            for i in range(bs):
                item = {
                    "input_ids": batch["input_ids"][i : i + 1].to(self.device),
                    "bbox": batch["bbox"][i : i + 1].to(self.device),
                    "pixel_values": batch["pixel_values"][i : i + 1].to(self.device),
                }
                if batch.get("attention_mask") is not None:
                    item["attention_mask"] = batch["attention_mask"][i : i + 1].to(self.device)
                samples.append(item)
                if max_samples is not None and len(samples) >= max_samples:
                    break
            if max_samples is not None and len(samples) >= max_samples:
                break

        if not samples:
            return {
                "num_samples": 0,
                "full_ms_per_sample": 0.0,
                "ee_ms_per_sample": 0.0,
                "wall_clock_speedup_percent": 0.0,
                "speedup_factor_vs_full": 1.0,
                "vanilla_full_ms_per_sample": None,
                "wall_clock_speedup_vs_vanilla_percent": None,
                "speedup_factor_vs_vanilla": None,
                "exit_head_overhead_ms": None,
            }

        def _sync() -> None:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

        n = len(samples)
        warmup_n = min(warmup_samples, n)

        # Warmup (trained EE model)
        for s in samples[:warmup_n]:
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                if self.is_ee_hamed:
                    self.model.set_early_exit_mode(enabled=False)
                    _ = self.model(**s)
                else:
                    _ = self.model(**s, compute_projections=False, compute_logits=True)

        # Full-depth timing (trained EE model with early exit disabled)
        _sync()
        t0 = time.perf_counter()
        for s in samples:
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                if self.is_ee_hamed:
                    self.model.set_early_exit_mode(enabled=False)
                    _ = self.model(**s)
                else:
                    _ = self.model(**s, compute_projections=False, compute_logits=True)
        _sync()
        full_elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Early-exit timing
        exit_counts = {l: 0 for l in self.exit_layers}
        if self.is_ee_hamed:
            ee_thresh_map: Optional[Dict[Union[int, str], float]] = None
            if exit_thresholds is not None:
                ee_thresh_map = {("text_visual_concat" if k == 0 else k): v for k, v in exit_thresholds.items()}
            self.model.set_early_exit_mode(enabled=True, global_threshold=threshold, exit_thresholds=ee_thresh_map)

        _sync()
        t1 = time.perf_counter()
        for s in samples:
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                if self.is_ee_hamed:
                    out = self.model(**s)
                    if out.exited_at is None:
                        exited_layer = self.exit_layers[-1]
                    elif "concat" in out.exited_at:
                        exited_layer = 0
                    else:
                        digits = "".join(ch for ch in out.exited_at if ch.isdigit())
                        exited_layer = int(digits) if digits else self.exit_layers[-1]
                else:
                    _, exited_layer = self.model.forward_early_exit(
                        **s,
                        criterion=criterion,
                        threshold=threshold,
                        exit_thresholds=exit_thresholds,
                        temperatures=temperatures,
                    )
            if exited_layer in exit_counts:
                exit_counts[exited_layer] += 1
        _sync()
        ee_elapsed_ms = (time.perf_counter() - t1) * 1000.0

        if self.is_ee_hamed:
            self.model.set_early_exit_mode(enabled=False)

        full_ms = full_elapsed_ms / n
        ee_ms = ee_elapsed_ms / n
        speedup_pct = (1.0 - ee_ms / max(full_ms, 1e-9)) * 100.0
        speedup_factor_full = full_ms / max(ee_ms, 1e-9)

        # Optional Vanilla LayoutLMv3-base (No-EE) timing as unbiased 1.0x reference
        vanilla_full_ms: Optional[float] = None
        speedup_vs_vanilla_pct: Optional[float] = None
        speedup_factor_vanilla: Optional[float] = None
        exit_head_overhead_ms: Optional[float] = None
        vanilla_error: Optional[str] = None

        if benchmark_vanilla:
            try:
                from transformers import LayoutLMv3ForSequenceClassification

                vanilla_model = LayoutLMv3ForSequenceClassification.from_pretrained(
                    vanilla_backbone_name,
                    num_labels=num_classes,
                ).to(self.device)
                vanilla_model.eval()

                for s in samples[:warmup_n]:
                    with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                        _ = vanilla_model(**s)

                _sync()
                t2 = time.perf_counter()
                for s in samples:
                    with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                        _ = vanilla_model(**s)
                _sync()
                vanilla_elapsed_ms = (time.perf_counter() - t2) * 1000.0

                vanilla_full_ms = float(vanilla_elapsed_ms / n)
                speedup_vs_vanilla_pct = float((1.0 - ee_ms / max(vanilla_full_ms, 1e-9)) * 100.0)
                speedup_factor_vanilla = float(vanilla_full_ms / max(ee_ms, 1e-9))
                exit_head_overhead_ms = float(full_ms - vanilla_full_ms)

                del vanilla_model
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception as exc:
                vanilla_error = f"Vanilla LayoutLMv3 benchmark skipped ({type(exc).__name__}: {exc})"

        result: Dict[str, Any] = {
            "num_samples": n,
            "full_ms_per_sample": float(full_ms),
            "ee_ms_per_sample": float(ee_ms),
            "wall_clock_speedup_percent": float(speedup_pct),
            "speedup_factor_vs_full": float(speedup_factor_full),
            "vanilla_full_ms_per_sample": vanilla_full_ms,
            "wall_clock_speedup_vs_vanilla_percent": speedup_vs_vanilla_pct,
            "speedup_factor_vs_vanilla": speedup_factor_vanilla,
            "exit_head_overhead_ms": exit_head_overhead_ms,
            "exit_distribution": {l: float(exit_counts[l] / n * 100.0) for l in self.exit_layers},
        }
        if vanilla_error is not None:
            result["vanilla_error"] = vanilla_error
        return result

    # ==========================================================================
    # 7. FULL EVALUATION PIPELINE + PARETO CURVE VISUALIZATION
    # ==========================================================================

    @staticmethod
    def plot_pareto_tradeoff(report: Dict[str, Any], output_dir: Union[str, Path]) -> Tuple[Path, Path]:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
        x_specs = [
            ("params_reduction", "Params Reduction (%)"),
            ("relative_latency_reduction", "Relative Latency Reduction (%)"),
        ]

        uncal_sweep = report.get("uncalibrated", {}).get("global_sweep", [])
        cal_sweep = report.get("calibrated", {}).get("global_sweep", [])
        heur = report.get("calibrated", {}).get("heuristic")
        heur_sweep = report.get("calibrated", {}).get("heuristic_epsilon_sweep", [])
        tuned_pt = report.get("calibrated", report.get("uncalibrated", {})).get("tuned_per_exit")
        custom_pt = report.get("calibrated", report.get("uncalibrated", {})).get("custom_per_exit")

        for ax, (x_key, x_label) in zip(axes, x_specs):
            if uncal_sweep:
                ux = [p[x_key] for p in uncal_sweep]
                uy = [p["adaptive_accuracy"] for p in uncal_sweep]
                ax.plot(ux, uy, "--o", markersize=3.5, color="#D55E00", label="Global (Uncalibrated)")
            if cal_sweep:
                cx = [p[x_key] for p in cal_sweep]
                cy = [p["adaptive_accuracy"] for p in cal_sweep]
                ax.plot(cx, cy, "-s", markersize=3.5, color="#0072B2", label="Global (Calibrated)")
                frontier = extract_pareto_frontier(cal_sweep, x_key=x_key, y_key="adaptive_accuracy")
                if frontier:
                    ax.plot(
                        [p[x_key] for p in frontier],
                        [p["adaptive_accuracy"] for p in frontier],
                        "-",
                        linewidth=2.2,
                        color="#009E73",
                        alpha=0.85,
                        label="Pareto Frontier (Calibrated)",
                    )
            if heur_sweep:
                hx = [p[x_key] for p in heur_sweep]
                hy = [p["adaptive_accuracy"] for p in heur_sweep]
                ax.scatter(hx, hy, marker="^", s=38, color="#CC79A7", alpha=0.8, label="Heuristic Sweep (eps)")
            if heur is not None:
                ax.scatter(
                    [heur[x_key]],
                    [heur["adaptive_accuracy"]],
                    marker="*",
                    s=150,
                    color="#000000",
                    zorder=6,
                    label=f"Heuristic (eps={heur.get('epsilon', 0.1):.2f})",
                )
            if tuned_pt is not None:
                ax.scatter(
                    [tuned_pt[x_key]],
                    [tuned_pt["adaptive_accuracy"]],
                    marker="D",
                    s=95,
                    color="#E69F00",
                    edgecolor="#000000",
                    zorder=7,
                    label="Per-Exit Tuned (Val->Test)",
                )
            if custom_pt is not None:
                ax.scatter(
                    [custom_pt[x_key]],
                    [custom_pt["adaptive_accuracy"]],
                    marker="P",
                    s=105,
                    color="#CC3311",
                    edgecolor="#000000",
                    zorder=7,
                    label="Per-Exit Custom",
                )
            ax.set_xlabel(x_label)
            ax.set_ylabel("Adaptive Accuracy (%)")
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(fontsize=8, loc="lower left")

        fig.suptitle("Early-Exit Pareto Efficiency: Accuracy vs. Compute Reduction", fontsize=12)
        fig.tight_layout()

        png_path = out_path / "fig_pareto_tradeoff.png"
        pdf_path = out_path / "fig_pareto_tradeoff.pdf"
        fig.savefig(png_path, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        plt.close(fig)
        return png_path, pdf_path

    def run_full_evaluation(
        self,
        test_loader: Any,
        val_loader: Optional[Any] = None,
        criterion: str = "max_confidence",
        threshold: float = 0.8,
        epsilon: float = 0.1,
        calibrate: bool = True,
        output_dir: Optional[Union[str, Path]] = None,
        benchmark_latency: bool = False,
        latency_max_samples: Optional[int] = None,
        benchmark_vanilla: bool = True,
        vanilla_backbone_name: str = "microsoft/layoutlmv3-base",
        num_classes: int = 16,
        exit_thresholds: Optional[Dict[int, float]] = None,
        tune_per_exit: bool = False,
        min_params_saved: float = 0.0,
        per_exit_lower_bounds: Optional[Dict[int, float]] = None,
        max_avg_exit_layer: Optional[float] = None,
        per_exit_search_mode: str = "coordinate",
        per_exit_grid_step: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Execute the complete Hamed et al. evaluation protocol:
            - Static per-exit metrics (uncalibrated & calibrated)
            - Global threshold sweep (0.0 -> 1.0 step 0.05) + Pareto frontier
            - Accuracy-Calibration Heuristic policy (fitted on val, evaluated on test)
            - Optional true wall-clock latency benchmark
            - JSON report + Pareto figure export
        """
        test_logits, test_labels = self.collect_all_logits(test_loader)
        uncal_static = self.evaluate_static_exits(test_logits, test_labels)
        uncal_single = self.evaluate_adaptive_inference(test_logits, test_labels, criterion=criterion, threshold=threshold)
        uncal_sweep = self.sweep_thresholds(test_logits, test_labels, criterion=criterion)
        uncal_pareto = extract_pareto_frontier(uncal_sweep, x_key="params_reduction", y_key="adaptive_accuracy")

        report: Dict[str, Any] = {
            "exit_layers": list(self.exit_layers),
            "criterion": criterion,
            "num_test_samples": int(test_labels.numel()),
            "param_ratios": {str(k): v for k, v in self.param_ratios.items()},
            "uncalibrated": {
                "static": {str(k): v for k, v in uncal_static.items()},
                "single_threshold": {"threshold": threshold, **uncal_single},
                "global_sweep": uncal_sweep,
                "pareto_frontier": uncal_pareto,
            },
        }

        temperatures: Optional[Dict[int, float]] = None
        heur_thresholds: Optional[Dict[int, float]] = None
        tuned_thresholds: Optional[Dict[int, float]] = None

        if exit_thresholds is not None:
            uncal_custom = self.evaluate_adaptive_inference(
                test_logits, test_labels, criterion=criterion, exit_thresholds=exit_thresholds
            )
            report["uncalibrated"]["custom_per_exit"] = uncal_custom

        if calibrate and val_loader is not None:
            val_logits, val_labels = self.collect_all_logits(val_loader)
            temperatures = self.fit_temperature_scaling(val_logits, val_labels)
            val_logits_cal = self.apply_temperature_scaling(val_logits, temperatures)
            test_logits_cal = self.apply_temperature_scaling(test_logits, temperatures)

            cal_static = self.evaluate_static_exits(test_logits_cal, test_labels)
            cal_single = self.evaluate_adaptive_inference(
                test_logits_cal, test_labels, criterion=criterion, threshold=threshold
            )
            cal_sweep = self.sweep_thresholds(test_logits_cal, test_labels, criterion=criterion)
            cal_pareto = extract_pareto_frontier(cal_sweep, x_key="params_reduction", y_key="adaptive_accuracy")

            heur_thresholds, val_cal_static = self.compute_heuristic_thresholds_from_val(
                val_logits_cal, val_labels, epsilon=epsilon
            )
            heur_res = self.evaluate_adaptive_inference(
                test_logits_cal,
                test_labels,
                criterion="max_confidence",
                exit_thresholds=heur_thresholds,
            )
            heur_res["epsilon"] = float(epsilon)

            eps_sweep: List[Dict[str, Any]] = []
            for eps_val in (0.05, 0.1, 0.2, 0.3, 0.5):
                tau_eps, _ = self.compute_heuristic_thresholds_from_val(val_logits_cal, val_labels, epsilon=eps_val)
                r_eps = self.evaluate_adaptive_inference(
                    test_logits_cal, test_labels, criterion="max_confidence", exit_thresholds=tau_eps
                )
                r_eps["epsilon"] = float(eps_val)
                eps_sweep.append(r_eps)

            report["num_val_samples"] = int(val_labels.numel())
            report["temperatures"] = {str(k): v for k, v in temperatures.items()}
            report["val_calibrated_static"] = {str(k): v for k, v in val_cal_static.items()}
            report["calibrated"] = {
                "static": {str(k): v for k, v in cal_static.items()},
                "single_threshold": {"threshold": threshold, **cal_single},
                "global_sweep": cal_sweep,
                "pareto_frontier": cal_pareto,
                "heuristic": heur_res,
                "heuristic_epsilon_sweep": eps_sweep,
            }
            if exit_thresholds is not None:
                report["calibrated"]["custom_per_exit"] = self.evaluate_adaptive_inference(
                    test_logits_cal, test_labels, criterion=criterion, exit_thresholds=exit_thresholds
                )
            if tune_per_exit:
                tuned_thresholds, tuned_val_metrics = self.tune_per_exit_thresholds_from_val(
                    val_logits_cal,
                    val_labels,
                    criterion=criterion,
                    min_params_saved=min_params_saved,
                    lower_bounds=per_exit_lower_bounds,
                    max_avg_exit_layer=max_avg_exit_layer,
                    search_mode=per_exit_search_mode,
                    grid_step=per_exit_grid_step,
                )
                tuned_test_res = self.evaluate_adaptive_inference(
                    test_logits_cal, test_labels, criterion=criterion, exit_thresholds=tuned_thresholds
                )
                tuned_test_res["min_params_saved"] = float(min_params_saved)
                tuned_test_res["max_avg_exit_layer"] = max_avg_exit_layer
                tuned_test_res["search_mode"] = per_exit_search_mode
                tuned_test_res["val_metrics"] = tuned_val_metrics
                report["calibrated"]["tuned_per_exit"] = tuned_test_res
        elif tune_per_exit and val_loader is not None:
            val_logits, val_labels = self.collect_all_logits(val_loader)
            tuned_thresholds, tuned_val_metrics = self.tune_per_exit_thresholds_from_val(
                val_logits,
                val_labels,
                criterion=criterion,
                min_params_saved=min_params_saved,
                lower_bounds=per_exit_lower_bounds,
                max_avg_exit_layer=max_avg_exit_layer,
                search_mode=per_exit_search_mode,
                grid_step=per_exit_grid_step,
            )
            tuned_test_res = self.evaluate_adaptive_inference(
                test_logits, test_labels, criterion=criterion, exit_thresholds=tuned_thresholds
            )
            tuned_test_res["min_params_saved"] = float(min_params_saved)
            tuned_test_res["max_avg_exit_layer"] = max_avg_exit_layer
            tuned_test_res["search_mode"] = per_exit_search_mode
            tuned_test_res["val_metrics"] = tuned_val_metrics
            report["num_val_samples"] = int(val_labels.numel())
            report["uncalibrated"]["tuned_per_exit"] = tuned_test_res

        if benchmark_latency:
            latency_thresholds = (
                exit_thresholds
                if exit_thresholds is not None
                else (tuned_thresholds if tuned_thresholds is not None else heur_thresholds)
            )
            report["latency_benchmark"] = self.benchmark_true_early_exit_latency(
                dataloader=test_loader,
                criterion=criterion,
                threshold=threshold,
                exit_thresholds=latency_thresholds,
                temperatures=temperatures,
                max_samples=latency_max_samples,
                benchmark_vanilla=benchmark_vanilla,
                vanilla_backbone_name=vanilla_backbone_name,
                num_classes=num_classes,
            )

        if output_dir is not None:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            (out_path / "evaluation_report.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
            png_path, pdf_path = self.plot_pareto_tradeoff(report, out_path)
            report["artifacts"] = {
                "report_json": str(out_path / "evaluation_report.json"),
                "pareto_png": str(png_path),
                "pareto_pdf": str(pdf_path),
            }

        return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Đánh giá Anytime Early-Exiting Inference cho DIC")
    parser.add_argument("--model_type", type=str, default="auto", choices=["auto", "dic", "dic_groupwise", "ee_hamed"])
    parser.add_argument("--checkpoint_path", type=str, default="outputs/exp2_supcon/model_final.pt")
    parser.add_argument("--data_dir", type=str, default="data/rvl_cdip_100")
    parser.add_argument("--output_dir", type=str, default="outputs/eval")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--exit_layers", type=int, nargs="+", default=[0, 1, 4, 8, 10, 12])
    parser.add_argument("--num_classes", type=int, default=16)
    parser.add_argument("--criterion", type=str, default="max_confidence", choices=["max_confidence", "entropy", "top12_margin"])
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--exit_thresholds", type=str, default=None)
    parser.add_argument("--tune_per_exit_thresholds", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--min_params_saved", type=float, default=0.0)
    parser.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sweep", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--benchmark_latency", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--latency_max_samples",
        type=int,
        default=None,
        help="Số mẫu đo wall-clock latency (mặc định None = đo toàn bộ test set, ví dụ 400 mẫu).",
    )
    parser.add_argument(
        "--benchmark_vanilla",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Đo thêm mốc chuẩn LayoutLMv3ForSequenceClassification thuần (No-EE) làm mẫu số 1.0x.",
    )
    parser.add_argument("--vanilla_backbone_name", type=str, default="microsoft/layoutlmv3-base")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, resolved_type = load_model_for_evaluation(
        model_type=args.model_type,
        checkpoint_path=args.checkpoint_path,
        num_classes=args.num_classes,
        exit_layers=args.exit_layers,
        device=args.device,
    )
    evaluator = EarlyExitEvaluator(model=model, exit_layers=args.exit_layers, device=args.device)

    if args.dry_run:
        dummy_loader = [
            {
                "pixel_values": torch.randn(4, 3, 224, 224),
                "input_ids": torch.randint(0, 1000, (4, 16), dtype=torch.long),
                "bbox": torch.zeros((4, 16, 4), dtype=torch.long),
                "attention_mask": torch.ones((4, 16), dtype=torch.long),
                "labels": torch.tensor([0, 5, 10, 15]),
            }
            for _ in range(3)
        ]
        val_loader = dummy_loader
        test_loader = dummy_loader
    else:
        val_loader = (
            build_cached_eval_loader(args.data_dir, split="val", batch_size=args.batch_size, max_samples=args.max_samples)
            if (args.calibrate or args.tune_per_exit_thresholds)
            else None
        )
        test_loader = build_cached_eval_loader(
            args.data_dir, split="test", batch_size=args.batch_size, max_samples=args.max_samples
        )

    exit_thr_map = parse_exit_thresholds(args.exit_thresholds)
    report = evaluator.run_full_evaluation(
        test_loader=test_loader,
        val_loader=val_loader,
        criterion=args.criterion,
        threshold=args.threshold,
        epsilon=args.epsilon,
        calibrate=args.calibrate,
        output_dir=args.output_dir,
        benchmark_latency=args.benchmark_latency,
        latency_max_samples=args.latency_max_samples,
        benchmark_vanilla=args.benchmark_vanilla,
        vanilla_backbone_name=args.vanilla_backbone_name,
        num_classes=args.num_classes,
        exit_thresholds=exit_thr_map,
        tune_per_exit=args.tune_per_exit_thresholds,
        min_params_saved=args.min_params_saved,
    )
    print(f"[Model={resolved_type}] Evaluated {report['num_test_samples']} test samples.")
    for l_str, m in report["uncalibrated"]["static"].items():
        print(
            f"  [Uncal] L{int(l_str):2d}: Acc={m['accuracy']:6.2f}% | F1={m['f1_macro']:.4f} "
            f"| ECE={m['ece']:.4f} | NLL={m['nll']:.4f} | AURC={m['aurc']:.4f}"
        )
    if "calibrated" in report:
        h = report["calibrated"]["heuristic"]
        print(
            f"  [Cal Heuristic eps={h['epsilon']:.2f}] Acc={h['adaptive_accuracy']:.2f}% | "
            f"ECE={h['ece']:.4f} | ParamsSaved={h['params_reduction']:.2f}% | "
            f"RelLatSaved={h['relative_latency_reduction']:.2f}%"
        )
    if "latency_benchmark" in report:
        lb = report["latency_benchmark"]
        msg = (
            f"  [True Latency n={lb['num_samples']}] "
            f"ModelFull={lb['full_ms_per_sample']:.2f}ms -> EE={lb['ee_ms_per_sample']:.2f}ms "
            f"(vs ModelFull: {lb['wall_clock_speedup_percent']:.2f}% / {lb['speedup_factor_vs_full']:.2f}x"
        )
        if lb.get("vanilla_full_ms_per_sample") is not None:
            msg += (
                f" | VanillaLayoutLMv3={lb['vanilla_full_ms_per_sample']:.2f}ms -> "
                f"vs Vanilla: {lb['wall_clock_speedup_vs_vanilla_percent']:.2f}% / "
                f"{lb['speedup_factor_vs_vanilla']:.2f}x, "
                f"ExitHeadOverhead={lb['exit_head_overhead_ms']:+.2f}ms"
            )
        elif lb.get("vanilla_error"):
            msg += f" | {lb['vanilla_error']}"
        msg += ")"
        print(msg)
    if "artifacts" in report:
        print(f"  Saved report & Pareto plot to: {report['artifacts']['report_json']}")


if __name__ == "__main__":
    main()
