from pathlib import Path
import torch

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
        probe_every_n_steps=0,
        landscape_grid_size=0,
        max_samples=4,
        device="cpu",
        use_amp=False,
        dry_run=True,
        resume=False,
    )
    assert len(payload["epoch_logs"]) == 1
    stdout = capsys.readouterr().out
    pos_g1_last = stdout.rfind("group1 Step 2/2")
    pos_g1_eval = stdout.find("group1 L1]")
    pos_g2_first = stdout.find("group2 Step 1/2")
    pos_g2_eval = stdout.find("group2 L4]")
    pos_g3_first = stdout.find("group3 Step 1/2")
    assert 0 <= pos_g1_last < pos_g1_eval < pos_g2_first < pos_g2_eval < pos_g3_first


def test_exp3_group_best_val_rollback_before_next_group(tmp_path: Path, monkeypatch, capsys) -> None:
    out_dir = tmp_path / "exp3_rollback"
    call_seq = []

    def fake_eval_group_val_loss(*, target_exit, **kwargs) -> float:
        call_seq.append(target_exit)
        g1_calls = sum(1 for x in call_seq if x == 1)
        if target_exit == 1:
            return 1.0 if g1_calls == 1 else 2.5
        return 1.0

    monkeypatch.setattr(exp_runner, "_evaluate_group_val_loss", fake_eval_group_val_loss)
    exp_runner.run_exp3_groupwise(
        data_dir=tmp_path,
        output_dir=out_dir,
        exit_layers=(1, 4),
        batch_size=2,
        grad_accum_steps=1,
        n_views=2,
        micro_batch_size=0,
        epochs=2,
        epochs_stage2=0,
        probe_every_n_steps=0,
        landscape_grid_size=0,
        max_samples=4,
        device="cpu",
        use_amp=False,
        dry_run=True,
        resume=False,
    )
    stdout = capsys.readouterr().out
    assert "Ep 1/2 | group1 L1] train=" in stdout and "-> NEW_BEST" in stdout
    assert "Ep 2/2 | group1 L1]" in stdout and "-> ROLLBACK(best=1.0000)" in stdout


def test_exp3_deterministic_resume_with_best_group_states(tmp_path: Path) -> None:
    d_full = tmp_path / "full"
    p_full = exp_runner.run_exp3_groupwise(
        data_dir=tmp_path,
        output_dir=d_full,
        exit_layers=(1, 4),
        batch_size=2,
        grad_accum_steps=1,
        n_views=2,
        epochs=2,
        warmup_ratio=0.0,
        eta_min_ratio=1.0,
        epochs_stage2=0,
        probe_every_n_steps=0,
        landscape_grid_size=0,
        max_samples=4,
        device="cpu",
        use_amp=False,
        dry_run=True,
        resume=False,
    )
    d_split = tmp_path / "split"
    exp_runner.run_exp3_groupwise(
        data_dir=tmp_path,
        output_dir=d_split,
        exit_layers=(1, 4),
        batch_size=2,
        grad_accum_steps=1,
        n_views=2,
        epochs=1,
        warmup_ratio=0.0,
        eta_min_ratio=1.0,
        epochs_stage2=0,
        probe_every_n_steps=0,
        landscape_grid_size=0,
        max_samples=4,
        device="cpu",
        use_amp=False,
        dry_run=True,
        resume=True,
    )
    p_split = exp_runner.run_exp3_groupwise(
        data_dir=tmp_path,
        output_dir=d_split,
        exit_layers=(1, 4),
        batch_size=2,
        grad_accum_steps=1,
        n_views=2,
        epochs=2,
        warmup_ratio=0.0,
        eta_min_ratio=1.0,
        epochs_stage2=0,
        probe_every_n_steps=0,
        landscape_grid_size=0,
        max_samples=4,
        device="cpu",
        use_amp=False,
        dry_run=True,
        resume=True,
    )
    assert len(p_full["epoch_logs"]) == 2
    assert len(p_split["epoch_logs"]) == 2
    assert abs(p_full["epoch_logs"][1]["val_total_loss"] - p_split["epoch_logs"][1]["val_total_loss"]) < 1e-5
