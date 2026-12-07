from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import Stage1SupConConfig, Stage2ClassifierConfig


def _arg(args: argparse.Namespace, primary: str, fallback: str | None, default: Any) -> Any:
    if hasattr(args, primary):
        val = getattr(args, primary)
        if val is not None or primary == "s1_base_temperature":
            return val
    if fallback is not None and hasattr(args, fallback):
        return getattr(args, fallback)
    return default


def _resolve_blur_sigma(args: argparse.Namespace, s1_def: Stage1SupConConfig) -> tuple[float, float]:
    raw = _arg(args, "s1_blur_sigma", None, list(s1_def.blur_sigma))
    vals = list(raw)
    if len(vals) != 2:
        raise ValueError(f"--s1_blur_sigma requires 2 values (min max), got {vals}")
    lo, hi = float(vals[0]), float(vals[1])
    if lo <= 0.0 or lo > hi:
        raise ValueError(f"--s1_blur_sigma must satisfy 0 < min <= max, got ({lo}, {hi})")
    return (lo, hi)


def _resolve_sub_dir(args: argparse.Namespace, attr: str, default_sub: str) -> str:
    val = getattr(args, attr, None)
    default_path = f"outputs/{default_sub}"
    out_root = getattr(args, "output_dir", "outputs")
    if val is None or (val == default_path and out_root != "outputs"):
        return str(Path(out_root) / default_sub)
    return str(val)


def _run_eval_for_checkpoint(
    args: argparse.Namespace,
    checkpoint_path: str,
    eval_out_dir: str,
    model_type: str = "auto",
) -> dict[str, Any]:
    import json
    from train_test.evaluate import (
        EarlyExitEvaluator,
        build_cached_eval_loader,
        load_model_for_evaluation,
        parse_exit_thresholds,
    )

    out_dir_path = Path(eval_out_dir)
    report_file = out_dir_path / "eval_report.json"
    if _arg(args, "resume", None, True) and report_file.exists():
        print(f"[Eval:{model_type}] Already completed at {report_file}, loading saved report.")
        return json.loads(report_file.read_text(encoding="utf-8"))

    s2_def = Stage2ClassifierConfig()
    eval_bs = _arg(args, "s2_eval_batch_size", "batch_size", s2_def.eval_batch_size)
    calibrate = _arg(args, "calibrate", None, s2_def.calibrate_temperature)
    epsilon = _arg(args, "epsilon", None, 0.1)
    benchmark_latency = _arg(args, "benchmark_latency", None, False)
    tune_per_exit = bool(_arg(args, "tune_per_exit_thresholds", None, False))
    min_params_saved = float(_arg(args, "min_params_saved", None, 0.0))
    exit_thr_map = parse_exit_thresholds(_arg(args, "exit_thresholds", None, None))
    per_exit_lower_bounds = parse_exit_thresholds(_arg(args, "per_exit_lower_bounds", None, None))
    max_avg_exit_layer = _arg(args, "max_avg_exit_layer", None, None)
    per_exit_search_mode = str(_arg(args, "per_exit_search_mode", None, "coordinate"))
    per_exit_grid_step = float(_arg(args, "per_exit_grid_step", None, 0.05))

    model, resolved_type = load_model_for_evaluation(
        model_type=model_type,
        checkpoint_path=checkpoint_path,
        num_classes=args.num_classes,
        exit_layers=args.exit_layers,
        device=args.device,
    )

    evaluator = EarlyExitEvaluator(
        model=model,
        exit_layers=args.exit_layers,
        device=args.device,
        use_amp=args.use_amp,
    )
    if args.dry_run:
        dummy_loader = [
            {
                "pixel_values": torch.randn(4, 3, 224, 224),
                "input_ids": torch.randint(0, 1000, (4, 16), dtype=torch.long),
                "bbox": torch.zeros((4, 16, 4), dtype=torch.long),
                "attention_mask": torch.ones((4, 16), dtype=torch.long),
                "labels": torch.tensor([0, 5, 10, 15]),
            }
        ]
        val_loader = dummy_loader if (calibrate or tune_per_exit) else None
        test_loader = dummy_loader
    else:
        val_loader = (
            build_cached_eval_loader(
                data_dir=args.data_dir,
                split="val",
                batch_size=eval_bs,
                num_workers=args.num_workers,
                max_samples=args.max_samples,
            )
            if (calibrate or tune_per_exit)
            else None
        )
        test_loader = build_cached_eval_loader(
            data_dir=args.data_dir,
            split="test",
            batch_size=eval_bs,
            num_workers=args.num_workers,
            max_samples=args.max_samples,
        )

    report = evaluator.run_full_evaluation(
        test_loader=test_loader,
        val_loader=val_loader,
        criterion=args.criterion,
        threshold=args.threshold,
        epsilon=epsilon,
        calibrate=calibrate,
        output_dir=eval_out_dir,
        benchmark_latency=benchmark_latency,
        exit_thresholds=exit_thr_map,
        tune_per_exit=tune_per_exit,
        min_params_saved=min_params_saved,
        per_exit_lower_bounds=per_exit_lower_bounds,
        max_avg_exit_layer=max_avg_exit_layer,
        per_exit_search_mode=per_exit_search_mode,
        per_exit_grid_step=per_exit_grid_step,
    )

    print(f"[Model={resolved_type}] Evaluated {report['num_test_samples']} samples.")
    for l in args.exit_layers:
        m = report["uncalibrated"]["static"][str(l)]
        print(
            f"Exit L{l:2d} [Uncal]: Acc={m['accuracy']:.2f}% | F1={m['f1_macro']:.4f} "
            f"| ECE={m['ece']:.4f} | NLL={m['nll']:.4f} | AURC={m['aurc']:.4f}"
        )
    if _arg(args, "sweep", None, True):
        sweep_rows = report.get("calibrated", {}).get("global_sweep", report["uncalibrated"]["global_sweep"])
        tag = "Cal" if "calibrated" in report else "Uncal"
        for row in sweep_rows:
            print(
                f"[{tag}] t={row['threshold']:.2f} | Acc={row['adaptive_accuracy']:.2f}% "
                f"| ECE={row['ece']:.4f} | AvgL={row['avg_exit_layer']:.2f} "
                f"| ParamsSaved={row['params_reduction']:.2f}% "
                f"| RelLatSaved={row['relative_latency_reduction']:.2f}%"
            )
    if "calibrated" in report and "heuristic" in report["calibrated"]:
        h = report["calibrated"]["heuristic"]
        print(
            f"[Cal Heuristic eps={h['epsilon']:.2f}] Acc={h['adaptive_accuracy']:.2f}% "
            f"| F1={h['f1_macro']:.4f} | NLL={h['nll']:.4f} | ECE={h['ece']:.4f} "
            f"| AvgL={h['avg_exit_layer']:.2f} | ParamsSaved={h['params_reduction']:.2f}% "
            f"| RelLatSaved={h['relative_latency_reduction']:.2f}%"
        )
    sec_key = "calibrated" if "calibrated" in report else "uncalibrated"
    if "tuned_per_exit" in report[sec_key]:
        tp = report[sec_key]["tuned_per_exit"]
        print(
            f"[Per-Exit Tuned ({sec_key})] thresholds={tp['exit_thresholds']} | "
            f"Acc={tp['adaptive_accuracy']:.2f}% | F1={tp['f1_macro']:.4f} | NLL={tp['nll']:.4f} "
            f"| ECE={tp['ece']:.4f} | AvgL={tp['avg_exit_layer']:.2f} "
            f"| ParamsSaved={tp['params_reduction']:.2f}% | RelLatSaved={tp['relative_latency_reduction']:.2f}%"
        )
    if "custom_per_exit" in report[sec_key]:
        cp = report[sec_key]["custom_per_exit"]
        print(
            f"[Per-Exit Custom ({sec_key})] thresholds={cp['exit_thresholds']} | "
            f"Acc={cp['adaptive_accuracy']:.2f}% | F1={cp['f1_macro']:.4f} | NLL={cp['nll']:.4f} "
            f"| ECE={cp['ece']:.4f} | AvgL={cp['avg_exit_layer']:.2f} "
            f"| ParamsSaved={cp['params_reduction']:.2f}% | RelLatSaved={cp['relative_latency_reduction']:.2f}%"
        )
    if "latency_benchmark" in report:
        lb = report["latency_benchmark"]
        print(
            f"[True Latency] Full={lb['full_ms_per_sample']:.2f}ms -> EE={lb['ee_ms_per_sample']:.2f}ms "
            f"(Speedup={lb['wall_clock_speedup_percent']:.2f}%)"
        )
    if "artifacts" in report:
        print(f"Saved evaluation report & Pareto plots to: {report['artifacts']['report_json']}")
    return report


def _run_standard_eval(args: argparse.Namespace) -> None:
    _run_eval_for_checkpoint(
        args=args,
        checkpoint_path=args.checkpoint_path,
        eval_out_dir=_resolve_sub_dir(args, "eval_output_dir", "eval"),
        model_type=_arg(args, "model_type", None, "auto"),
    )


def _run_exp3_from_args(args: argparse.Namespace) -> None:
    from train_test.exp_runner import run_exp3_groupwise

    s1_def = Stage1SupConConfig()
    s2_def = Stage2ClassifierConfig()
    run_exp3_groupwise(
        data_dir=args.data_dir,
        output_dir=_resolve_sub_dir(args, "exp3_dir", "exp3_groupwise"),
        exit_layers=args.exit_layers,
        num_classes=args.num_classes,
        weighting_mode=_arg(args, "s1_exit_weighting", "weighting_mode", s1_def.exit_weighting),
        gamma=_arg(args, "s1_gamma", "gamma", s1_def.gamma),
        batch_size=_arg(args, "s1_batch_size", "batch_size", s1_def.batch_size),
        grad_accum_steps=_arg(args, "s1_grad_accum_steps", "grad_accum_steps", s1_def.grad_accum_steps),
        sampler=_arg(args, "s1_sampler", None, s1_def.sampler),
        pk_p=_arg(args, "s1_pk_p", None, s1_def.pk_p),
        pk_k=_arg(args, "s1_pk_k", None, s1_def.pk_k),
        epochs=_arg(args, "s1_epochs", "epochs", s1_def.epochs),
        lr=_arg(args, "s1_lr", "lr", s1_def.lr),
        weight_decay=_arg(args, "s1_weight_decay", "weight_decay", s1_def.weight_decay),
        exclude_bias_norm=_arg(args, "s1_exclude_bias_norm", None, s1_def.exclude_bias_norm),
        warmup_ratio=_arg(args, "s1_warmup_ratio", "warmup_ratio", s1_def.warmup_ratio),
        warmup_start_lr_ratio=_arg(args, "s1_warmup_start_lr_ratio", None, s1_def.warmup_start_lr_ratio),
        eta_min_ratio=_arg(args, "s1_eta_min_ratio", None, s1_def.eta_min),
        temperature=_arg(args, "s1_temperature", "temperature", s1_def.temperature),
        base_temperature=_arg(args, "s1_base_temperature", None, s1_def.base_temperature),
        smoothing_coeff=_arg(args, "s1_smoothing_coeff", "smoothing_coeff", s1_def.smoothing_coeff),
        use_lars=_arg(args, "s1_use_lars", "use_lars", s1_def.use_lars),
        lars_eta=_arg(args, "s1_lars_eta", None, s1_def.lars_eta),
        max_grad_norm=_arg(args, "s1_max_grad_norm", None, s1_def.max_grad_norm),
        max_shear=_arg(args, "s1_max_shear", None, s1_def.max_shear),
        brightness_range=s1_def.brightness_range,
        p_blur=_arg(args, "s1_p_blur", None, s1_def.p_blur),
        blur_sigma=_resolve_blur_sigma(args, s1_def),
        noise_std=_arg(args, "s1_noise_std", None, s1_def.noise_std),
        p_erase=_arg(args, "s1_p_erase", None, s1_def.p_erase),
        epochs_stage2=_arg(args, "s2_epochs", "epochs_stage2", s2_def.epochs),
        batch_size_stage2=_arg(args, "s2_batch_size", "batch_size", s2_def.batch_size),
        eval_batch_size=_arg(args, "s2_eval_batch_size", None, s2_def.eval_batch_size),
        grad_accum_steps_stage2=_arg(args, "s2_grad_accum_steps", "grad_accum_steps", s2_def.grad_accum_steps),
        lr_stage2=_arg(args, "s2_lr", "lr_stage2", s2_def.lr),
        weight_decay_stage2=_arg(args, "s2_weight_decay", "weight_decay", s2_def.weight_decay),
        label_smoothing_stage2=_arg(args, "s2_label_smoothing", None, s2_def.label_smoothing),
        use_aug_stage2=_arg(args, "s2_use_aug", None, s2_def.use_augmentation),
        max_samples=args.max_samples,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        use_amp=args.use_amp,
        use_checkpointing=args.use_checkpointing,
        dry_run=args.dry_run,
        run_stage2_probe=args.run_stage2_probe,
        resume=_arg(args, "resume", None, True),
        stage1_ckpt_for_stage2=_arg(args, "s1_ckpt_for_s2", None, "best"),
        n_views=_arg(args, "s1_n_views", None, s1_def.n_views),
        micro_batch_size=_arg(args, "s1_micro_batch_size", None, s1_def.micro_batch_size),
        max_run_hours=_arg(args, "max_run_hours", None, s1_def.max_run_hours),
        word_dropout_prob=_arg(args, "s1_word_dropout", None, s1_def.word_dropout_prob),
        bbox_jitter=_arg(args, "s1_bbox_jitter", None, s1_def.bbox_jitter),
        early_stopping_patience=_arg(args, "s1_early_stopping_patience", None, s1_def.early_stopping_patience),
    )


def main_app(args: argparse.Namespace) -> None:
    if args.mode == "exp3_groupwise":
        _run_exp3_from_args(args)
    elif args.mode == "evaluate_standard":
        _run_standard_eval(args)
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")


def build_parser() -> argparse.ArgumentParser:
    s1_def = Stage1SupConConfig()
    s2_def = Stage2ClassifierConfig()

    parser = argparse.ArgumentParser(description="Exp3 Groupwise SupCon-ST Early-Exiting DIC Runner")
    parser.add_argument(
        "--mode",
        type=str,
        default="exp3_groupwise",
        choices=["exp3_groupwise", "evaluate_standard"],
    )
    parser.add_argument("--data_dir", type=str, default="data/rvl_cdip_100")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--exp3_dir", type=str, default="outputs/exp3_groupwise")
    parser.add_argument("--exit_layers", type=int, nargs="+", default=[1, 4, 8, 10, 12])
    parser.add_argument("--num_classes", type=int, default=16)

    s1_grp = parser.add_argument_group("Stage 1 Groupwise Contrastive Learning")
    s1_grp.add_argument("--s1_epochs", type=int, default=s1_def.epochs)
    s1_grp.add_argument("--s1_batch_size", type=int, default=s1_def.batch_size)
    s1_grp.add_argument("--s1_grad_accum_steps", type=int, default=s1_def.grad_accum_steps)
    s1_grp.add_argument("--s1_n_views", type=int, default=s1_def.n_views)
    s1_grp.add_argument("--s1_micro_batch_size", type=int, default=s1_def.micro_batch_size)
    s1_grp.add_argument("--s1_sampler", type=str, default=s1_def.sampler, choices=["pk", "random"])
    s1_grp.add_argument("--s1_pk_p", type=int, default=s1_def.pk_p)
    s1_grp.add_argument("--s1_pk_k", type=int, default=s1_def.pk_k)
    s1_grp.add_argument("--s1_lr", type=float, default=s1_def.lr)
    s1_grp.add_argument("--s1_weight_decay", type=float, default=s1_def.weight_decay)
    s1_grp.add_argument("--s1_exclude_bias_norm", action=argparse.BooleanOptionalAction, default=s1_def.exclude_bias_norm)
    s1_grp.add_argument("--s1_warmup_ratio", type=float, default=s1_def.warmup_ratio)
    s1_grp.add_argument("--s1_warmup_start_lr_ratio", type=float, default=s1_def.warmup_start_lr_ratio)
    s1_grp.add_argument("--s1_eta_min_ratio", type=float, default=s1_def.eta_min)
    s1_grp.add_argument("--s1_temperature", type=float, default=s1_def.temperature)
    s1_grp.add_argument("--s1_base_temperature", type=float, default=s1_def.base_temperature)
    s1_grp.add_argument("--s1_smoothing_coeff", type=float, default=s1_def.smoothing_coeff)
    s1_grp.add_argument("--s1_use_lars", action=argparse.BooleanOptionalAction, default=s1_def.use_lars)
    s1_grp.add_argument("--s1_lars_eta", type=float, default=s1_def.lars_eta)
    s1_grp.add_argument("--s1_max_grad_norm", type=float, default=s1_def.max_grad_norm)
    s1_grp.add_argument("--s1_max_shear", type=float, default=s1_def.max_shear)
    s1_grp.add_argument("--s1_p_blur", type=float, default=s1_def.p_blur)
    s1_grp.add_argument("--s1_blur_sigma", type=float, nargs=2, default=list(s1_def.blur_sigma), metavar=("MIN", "MAX"))
    s1_grp.add_argument("--s1_noise_std", type=float, default=s1_def.noise_std)
    s1_grp.add_argument("--s1_p_erase", type=float, default=s1_def.p_erase)
    s1_grp.add_argument("--s1_word_dropout", type=float, default=s1_def.word_dropout_prob)
    s1_grp.add_argument("--s1_bbox_jitter", type=int, default=s1_def.bbox_jitter)
    s1_grp.add_argument("--s1_early_stopping_patience", type=int, default=s1_def.early_stopping_patience)
    s1_grp.add_argument("--s1_exit_weighting", type=str, default=s1_def.exit_weighting, choices=["uniform", "subgraph_paper", "subgraph_repo"])
    s1_grp.add_argument("--s1_gamma", type=float, default=s1_def.gamma)

    s2_grp = parser.add_argument_group("Stage 2 Frozen-Backbone Classifier Probe")
    s2_grp.add_argument("--s2_epochs", type=int, default=s2_def.epochs)
    s2_grp.add_argument("--s2_batch_size", type=int, default=s2_def.batch_size)
    s2_grp.add_argument("--s2_eval_batch_size", type=int, default=s2_def.eval_batch_size)
    s2_grp.add_argument("--s2_grad_accum_steps", type=int, default=s2_def.grad_accum_steps)
    s2_grp.add_argument("--s2_lr", type=float, default=s2_def.lr)
    s2_grp.add_argument("--s2_weight_decay", type=float, default=s2_def.weight_decay)
    s2_grp.add_argument("--s2_label_smoothing", type=float, default=s2_def.label_smoothing)
    s2_grp.add_argument("--s2_use_aug", action=argparse.BooleanOptionalAction, default=s2_def.use_augmentation)
    s2_grp.add_argument("--s1_ckpt_for_s2", type=str, default="best", choices=["best", "final"])

    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=0 if sys.platform.startswith("win") else 2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use_amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry_run", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--run_stage2_probe", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max_run_hours", type=float, default=s1_def.max_run_hours)

    parser.add_argument("--checkpoint_path", type=str, default="outputs/exp3_groupwise/model_best.pt")
    parser.add_argument("--model_type", type=str, default="auto", choices=["auto", "dic", "dic_groupwise", "ee_hamed"])
    parser.add_argument("--eval_output_dir", type=str, default="outputs/eval")
    parser.add_argument("--criterion", type=str, default="max_confidence", choices=["max_confidence", "entropy", "top12_margin"])
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--exit_thresholds", type=str, default=None)
    parser.add_argument("--tune_per_exit_thresholds", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--min_params_saved", type=float, default=0.0)
    parser.add_argument("--per_exit_lower_bounds", type=str, default=None)
    parser.add_argument("--max_avg_exit_layer", type=float, default=None)
    parser.add_argument("--per_exit_search_mode", type=str, default="coordinate", choices=["coordinate", "exhaustive"])
    parser.add_argument("--per_exit_grid_step", type=float, default=0.05)
    parser.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=s2_def.calibrate_temperature)
    parser.add_argument("--benchmark_latency", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--sweep", action=argparse.BooleanOptionalAction, default=True)

    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    main_app(args)
