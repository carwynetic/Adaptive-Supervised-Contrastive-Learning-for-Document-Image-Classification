# AGENTS.md — Branch `Phuc` (Exp 3 Groupwise Only)

## Archive Boundary
- **Do NOT read, edit, import from, or delete anything inside `archive/` unless the user explicitly asks.**
- `archive/` holds legacy Exp 1, Exp 2, gradient-conflict probing/plotting, `DICTrainer`, OCR preparation scripts, and reference datasets/configs kept solely for historical backup.

## Active Architecture (Exp 3 Groupwise + Evaluation)
- **Entrypoint:** `main.py` (`--mode exp3_groupwise` and `--mode evaluate_standard`).
- **Model:** `model/DIC.py` (`DIC` + `model/modules/layoutlmv3.py`, `ee_modules.py`, `projector.py`).
- **Data:** `data_processing/data_processing.py` (`RVLCDIPCachedDataset`, `MultimodalCollator`, `PKBatchSampler`, `get_transforms`, `get_smooth_labels`) using pre-cached `ocr_cache/` datasets.
- **Training (`train_test/exp_runner.py` -> `run_exp3_groupwise`):**
  - **Stage 1 (Groupwise SupCon-ST):**
    - Full-batch execution per step (no `micro_batch` / `GradCache` splitting).
    - **Group-outer, Batch-inner** order per epoch: `Group 1` runs all `batch 1..n` updating continuously by the latest batch, recomputes hidden-state caches on CPU RAM, then `Group 2` runs `batch 1..n`, continuing sequentially through the final group (`L12`).
    - `stage1_best.pt` is saved at the end of each epoch by the **lowest validation loss of the final exit layer (`L12`)**.
    - `checkpoint_stage1_last.pt` is saved atomically every epoch for `--resume` across sessions (`--max_run_hours`).
  - **Stage 2 (Frozen-Backbone Classifier):**
    - Freezes encoder and trains `exit_heads` with CE loss; `model_best.pt` is saved by the **highest `val_heuristic_accuracy`**.
- **Evaluation (`train_test/evaluate.py`):**
  - Supports temperature calibration, accuracy-calibration heuristic, global sweep, exhaustive/coordinate per-exit threshold grid search (`--per_exit_search_mode exhaustive`, `--per_exit_lower_bounds`, `--max_avg_exit_layer`), and wall-clock latency benchmarking.

## Code & Testing Rules
- Keep `main.py`, `train_test/exp_runner.py`, and `tests/test_exp3_groupwise.py` free of `#` comments (except `# Source:`) and docstrings.
- Verify changes with `python -m pytest tests/test_exp3_groupwise.py -v` before pushing to `Phuc`.
