import ast
import io
from pathlib import Path
import tokenize
import torch

import main as root_main
from train_test.evaluate import EarlyExitEvaluator
import train_test.exp_runner as exp_runner


def test_exp3_group_outer_batch_inner_order_and_fullbatch(tmp_path: Path, capsys) -> None:
    out_dir = tmp_path / "exp3_order"
    payload = exp_runner.run_exp3_groupwise(
        data_dir=tmp_path,
        output_dir=out_dir,
        exit_layers=(1, 4, 12),
        batch_size=2,
        grad_accum_steps=1,
        n_views=4,
        micro_batch_size=0,
        epochs=1,
        epochs_stage2=0,
        max_samples=4,
        device="cpu",
        use_amp=False,
        dry_run=True,
        resume=False,
    )
    assert len(payload["epoch_logs"]) == 1
    assert "val_final_loss" in payload["epoch_logs"][0]
    stdout = capsys.readouterr().out
    pos_g1_last = stdout.rfind("group1 Step 2/2")
    pos_g1_done = stdout.find("group1 L1]")
    pos_g2_first = stdout.find("group2 Step 1/2")
    pos_g2_done = stdout.find("group2 L4]")
    pos_g3_first = stdout.find("group3 Step 1/2")
    assert 0 <= pos_g1_last < pos_g1_done < pos_g2_first < pos_g2_done < pos_g3_first
    assert "val(L12)=" in stdout and "L1=" in stdout and "L4=" in stdout and "L12=" in stdout


def test_exp3_stage1_best_selected_by_final_layer_val_loss(tmp_path: Path, monkeypatch) -> None:
    out_dir = tmp_path / "exp3_best_l12"
    calls = {"n": 0}

    def fake_eval_supcon(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "total_loss": 2.0,
                "exit_losses": {"1": 1.0, "4": 2.0, "12": 3.0},
            }
        return {
            "total_loss": 4.0,
            "exit_losses": {"1": 5.0, "4": 4.5, "12": 2.5},
        }

    monkeypatch.setattr(exp_runner, "_evaluate_dic_supcon_loss", fake_eval_supcon)
    payload = exp_runner.run_exp3_groupwise(
        data_dir=tmp_path,
        output_dir=out_dir,
        exit_layers=(1, 4, 12),
        batch_size=2,
        grad_accum_steps=1,
        n_views=2,
        epochs=2,
        epochs_stage2=0,
        max_samples=4,
        device="cpu",
        use_amp=False,
        dry_run=True,
        resume=False,
    )
    assert payload["epoch_logs"][0]["val_final_loss"] == 3.0
    assert payload["epoch_logs"][1]["val_final_loss"] == 2.5
    ck = torch.load(out_dir / "checkpoint_stage1_last.pt", map_location="cpu", weights_only=False)
    assert abs(ck["best_s1_val_loss"] - 2.5) < 1e-6
    assert ck["epochs_no_improve"] == 0


def test_exp3_deterministic_resume_and_stage2_best(tmp_path: Path) -> None:
    d_split = tmp_path / "split"
    exp_runner.run_exp3_groupwise(
        data_dir=tmp_path,
        output_dir=d_split,
        exit_layers=(1, 4),
        batch_size=2,
        grad_accum_steps=1,
        n_views=2,
        epochs=1,
        epochs_stage2=1,
        warmup_ratio=0.0,
        eta_min_ratio=1.0,
        max_samples=4,
        device="cpu",
        use_amp=False,
        dry_run=True,
        resume=True,
    )
    assert (d_split / "checkpoint_stage1_last.pt").exists()
    assert (d_split / "stage1_best.pt").exists()
    assert (d_split / "stage1_final.pt").exists()
    assert (d_split / "model_best.pt").exists()
    (d_split / "gradient_conflict_log.json").unlink()
    (d_split / "model_final.pt").unlink()
    (d_split / "checkpoint_stage2_last.pt").unlink()

    p_resumed = exp_runner.run_exp3_groupwise(
        data_dir=tmp_path,
        output_dir=d_split,
        exit_layers=(1, 4),
        batch_size=2,
        grad_accum_steps=1,
        n_views=2,
        epochs=2,
        epochs_stage2=1,
        warmup_ratio=0.0,
        eta_min_ratio=1.0,
        max_samples=4,
        device="cpu",
        use_amp=False,
        dry_run=True,
        resume=True,
    )
    assert [e["epoch"] for e in p_resumed["epoch_logs"]] == [1, 2]
    assert len(p_resumed["stage2_logs"]) == 1


def test_cli_exp3_and_evaluate_parser_and_gridsearch() -> None:
    parser = root_main.build_parser()
    a1 = parser.parse_args(
        [
            "--mode",
            "exp3_groupwise",
            "--exit_layers",
            "1",
            "4",
            "8",
            "10",
            "12",
            "--s1_blur_sigma",
            "0.5",
            "3.0",
        ]
    )
    assert a1.mode == "exp3_groupwise"
    assert a1.exit_layers == [1, 4, 8, 10, 12]
    assert a1.s1_blur_sigma == [0.5, 3.0]

    a2 = parser.parse_args(
        [
            "--mode",
            "evaluate_standard",
            "--per_exit_search_mode",
            "exhaustive",
            "--per_exit_lower_bounds",
            "1:0.58,4:0.02,8:0.65,10:0.65",
            "--max_avg_exit_layer",
            "5.0",
        ]
    )
    assert a2.per_exit_search_mode == "exhaustive"
    assert a2.max_avg_exit_layer == 5.0

    ev = EarlyExitEvaluator(model=torch.nn.Linear(4, 4), exit_layers=(1, 4, 8, 10, 12), device="cpu", use_amp=False)
    n = 8
    val_labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    val_logits = {l: torch.zeros((n, 4)) for l in (1, 4, 8, 10, 12)}
    val_logits[1][:, 0] = 2.0
    val_logits[4][torch.arange(n), val_labels] = 5.0
    val_logits[8][torch.arange(n), val_labels] = 5.0
    val_logits[10][torch.arange(n), val_labels] = 5.0
    val_logits[12][torch.arange(n), val_labels] = 5.0
    thr, met = ev.tune_per_exit_thresholds_from_val(
        val_logits=val_logits,
        val_labels=val_labels,
        lower_bounds={1: 0.9, 4: 0.5, 8: 0.65, 10: 0.65},
        max_avg_exit_layer=5.0,
        search_mode="exhaustive",
        grid_step=0.25,
    )
    assert thr[1] >= 0.9
    assert met["avg_exit_layer"] <= 5.0
    assert met["adaptive_accuracy"] == 100.0


def test_no_comments_or_docstrings_in_active_exp3_files() -> None:
    root = Path(__file__).resolve().parents[1]
    targets = [
        root / "main.py",
        root / "train_test" / "exp_runner.py",
        root / "tests" / "test_exp3_groupwise.py",
    ]
    for path in targets:
        src = path.read_text(encoding="utf-8")
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                assert tok.string.startswith("# Source:"), f"Unexpected comment in {path}: {tok.string}"
        tree = ast.parse(src)
        assert ast.get_docstring(tree) is None, f"Module docstring in {path}"
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                assert ast.get_docstring(node) is None, f"Docstring on {node.name} in {path}"
