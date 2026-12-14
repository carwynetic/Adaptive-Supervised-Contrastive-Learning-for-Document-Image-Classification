from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_processing.data_processing import preprocess_rvl_dataset
from train_test.evaluate import (
    EarlyExitEvaluator,
    build_cached_eval_loader,
    load_model_for_evaluation,
)
from train_test.exp_runner import run_dic_experiment
from utils.config import Stage1SupConConfig, Stage2ClassifierConfig


def run_preprocess(args: argparse.Namespace) -> None:
    if not args.raw_data_path:
        raise ValueError("--raw_data_path is required for mode=preprocess.")
    summary = preprocess_rvl_dataset(
        src_path=args.raw_data_path,
        dst_dir=args.data_dir,
        image_size=args.image_size,
        force=args.force,
    )
    print(json.dumps(summary, indent=2))


def run_eval(args: argparse.Namespace, ckpt_override: str | None = None, out_override: str | None = None) -> dict[str, Any]:
    ckpt_path = ckpt_override or args.checkpoint_path
    eval_dir = Path(out_override or args.eval_output_dir)

    model, m_type, resolved_exits = load_model_for_evaluation(
        checkpoint_path=ckpt_path,
        num_classes=args.num_classes,
        exit_layers=args.eval_exit_layers,
        device=args.device,
        config_dir=args.config_dir,
        pretrained_dir=args.pretrained_dir,
    )
    evaluator = EarlyExitEvaluator(
        model=model,
        exit_layers=resolved_exits,
        device=args.device,
        use_amp=args.use_amp,
    )

    val_loader = build_cached_eval_loader(
        args.data_dir, "val", args.s2_eval_batch_size, args.num_workers,
        preload_images=args.preload_images, config_dir=args.config_dir,
    )
    test_loader = build_cached_eval_loader(
        args.data_dir, "test", args.s2_eval_batch_size, args.num_workers,
        preload_images=args.preload_images, config_dir=args.config_dir,
    )

    report = evaluator.run_full_evaluation(
        test_loader=test_loader,
        val_loader=val_loader,
        output_dir=eval_dir,
        seed=args.seed,
    )
    final_l = str(resolved_exits[-1])
    cal = report.get("calibrated", {})
    l_final_acc = cal.get("static", report["uncalibrated"]["static"])[final_l]["accuracy"]
    cv1 = cal.get("cv5_monotonic_msp", {}).get("delta_0.010", {}).get("test", {})
    fus1 = cal.get("cumulative_fusion", {}).get("cv5_monotonic_msp", {}).get("delta_0.010", {}).get("test", {})
    print(
        f"[Eval:{m_type}] Exits={list(resolved_exits)} | L{final_l}={l_final_acc:.2f}% | "
        f"CV5-MSP(d=1%): Acc={cv1.get('adaptive_accuracy', 0.0):.2f}%, AvgL={cv1.get('avg_exit_layer', 0.0):.2f}, "
        f"FLOPsSaved={cv1.get('true_flops_reduction', 0.0):.1f}% | "
        f"Fusion(d=1%): Acc={fus1.get('adaptive_accuracy', 0.0):.2f}%, AvgL={fus1.get('avg_exit_layer', 0.0):.2f}"
    )
    return report


def run_train_dic(args: argparse.Namespace) -> None:
    s1_cfg = Stage1SupConConfig(
        strategy=args.strategy,
        epochs=args.s1_epochs,
        batch_size=args.s1_batch_size,
        grad_accum_steps=args.s1_grad_accum_steps,
        n_views=args.s1_n_views,
        pk_p=args.s1_pk_p,
        pk_k=args.s1_pk_k,
        temperature=args.s1_temperature,
        base_temperature=args.s1_temperature,
        smoothing_coeff=args.s1_smoothing_coeff,
        lr=args.s1_lr,
        weight_decay=args.s1_weight_decay,
        freeze_word_embeddings=args.freeze_word_embeddings,
        projector_warmup_epochs=args.projector_warmup_epochs,
        early_stopping_patience=args.s1_patience,
        token_mask_prob=args.token_mask_prob,
        bbox_jitter=args.bbox_jitter,
    )
    s2_cfg = Stage2ClassifierConfig(
        epochs=args.s2_epochs,
        batch_size=args.s2_batch_size,
        eval_batch_size=args.s2_eval_batch_size,
        lr=args.s2_lr,
        weight_decay=args.s2_weight_decay,
        dropout=args.s2_dropout,
        label_smoothing=args.s2_label_smoothing,
    )
    summary = run_dic_experiment(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        exit_layers=args.exit_layers,
        num_classes=args.num_classes,
        s1_cfg=s1_cfg,
        s2_cfg=s2_cfg,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
        use_amp=args.use_amp,
        use_checkpointing=args.use_checkpointing,
        preload_images=args.preload_images,
        config_dir=args.config_dir,
        checkpoint_dir=args.pretrained_dir,
    )
    if args.run_eval:
        run_eval(args, ckpt_override=summary["best_checkpoint"], out_override=str(Path(args.output_dir) / "eval"))


def build_parser() -> argparse.ArgumentParser:
    s1 = Stage1SupConConfig()
    s2 = Stage2ClassifierConfig()

    p = argparse.ArgumentParser(description="Adaptive SupCon-ST Early-Exit DIC Runner")
    p.add_argument("--mode", type=str, required=True, choices=["preprocess", "train_dic", "evaluate"])
    p.add_argument("--raw_data_path", type=str, default=None, help="Source zip or raw dataset folder for mode=preprocess")
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--force", action=argparse.BooleanOptionalAction, default=False)

    p.add_argument("--data_dir", type=str, default="data/rvl_cdip_100_clean")
    p.add_argument("--output_dir", type=str, default="outputs/dic_run")
    p.add_argument("--config_dir", type=str, default=None)
    p.add_argument("--pretrained_dir", type=str, default=None)
    p.add_argument("--exit_layers", type=int, nargs="+", default=[1, 4, 8, 10, 12])
    p.add_argument("--num_classes", type=int, default=16)

    p.add_argument("--strategy", type=str, default=s1.strategy, choices=["bp", "ep_rec", "ep_norec", "batch_rec", "batch_norec"])
    p.add_argument("--s1_epochs", type=int, default=s1.epochs)
    p.add_argument("--s1_batch_size", type=int, default=s1.batch_size)
    p.add_argument("--s1_grad_accum_steps", type=int, default=s1.grad_accum_steps)
    p.add_argument("--s1_n_views", type=int, default=s1.n_views)
    p.add_argument("--s1_pk_p", type=int, default=s1.pk_p)
    p.add_argument("--s1_pk_k", type=int, default=s1.pk_k)
    p.add_argument("--s1_temperature", type=float, default=s1.temperature)
    p.add_argument("--s1_smoothing_coeff", type=float, default=s1.smoothing_coeff)
    p.add_argument("--s1_lr", type=float, default=s1.lr)
    p.add_argument("--s1_weight_decay", type=float, default=s1.weight_decay)
    p.add_argument("--freeze_word_embeddings", action=argparse.BooleanOptionalAction, default=s1.freeze_word_embeddings)
    p.add_argument("--projector_warmup_epochs", type=int, default=s1.projector_warmup_epochs)
    p.add_argument("--s1_patience", type=int, default=s1.early_stopping_patience)
    p.add_argument("--token_mask_prob", type=float, default=s1.token_mask_prob)
    p.add_argument("--bbox_jitter", type=int, default=s1.bbox_jitter)

    p.add_argument("--s2_epochs", type=int, default=s2.epochs)
    p.add_argument("--s2_batch_size", type=int, default=s2.batch_size)
    p.add_argument("--s2_eval_batch_size", type=int, default=s2.eval_batch_size)
    p.add_argument("--s2_lr", type=float, default=s2.lr)
    p.add_argument("--s2_weight_decay", type=float, default=s2.weight_decay)
    p.add_argument("--s2_dropout", type=float, default=s2.dropout)
    p.add_argument("--s2_label_smoothing", type=float, default=s2.label_smoothing)

    p.add_argument("--run_eval", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--checkpoint_path", type=str, default=None)
    p.add_argument("--eval_output_dir", type=str, default="outputs/eval")
    p.add_argument("--eval_exit_layers", type=int, nargs="+", default=None)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--use_amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use_checkpointing", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--preload_images", action=argparse.BooleanOptionalAction, default=True)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.mode == "preprocess":
        run_preprocess(args)
    elif args.mode == "train_dic":
        run_train_dic(args)
    elif args.mode == "evaluate":
        run_eval(args)
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()
