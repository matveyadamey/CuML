# Experiment pipelines Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement inline. Final controller authorization permits two named commits and normal push of feat/baseline-pipeline only.

**Goal:** Сохранить исторические эксперименты и воспроизводимые исправленные training pipelines без повторного полного обучения.

**Architecture:** `src/walkforward.py` реализует общий calendar-block engine и native checkpoints. `src/experiment_search.py` использует тот же engine для AUC/Optuna и импортирует только явно помеченные historical evidence. Один CLI сохраняет lifecycle до чтения config и включает fit только с `--train`.

**Tech Stack:** Python, pandas, CatBoost, Optuna SQLite, существующий schema-v1 tracking.

**Spec:** Утверждённая карта `C:/Users/terno/.omp/scratch/cuml-pipeline-integration/current-structure.md`; компактная спецификация ниже.

## Global Constraints

- Изолированная feature-ветка основана на Matvey main c28dfb9; baseline API и опубликованные baseline records не изменяются.
- Никакого local fit, даже tiny; fit tests и smoke только на cuml-laptop с утверждённым absolute venv guard.
- Общие timestamp cuts, maturity purge, horizons 1d/1w, train [2011,2023), val [2023,2025), без test.
- Refit: cleaner fit на mature past каждого шага. Continue: immutable cleaner первого mature блока, CPU init_model, freshly mature rows.
- Compare initial/refit сохраняет CPU/GPU capability (preset GPU devices0); append принудительно CPU без GPU-only params. AUC/Optuna CPU.
- Явные experiment params, актуальные features/label_weights/profit dict/prediction_frame; native final cbm+JSON всех режимов.
- AUC: шесть complexity configs, tolerance .001, min(iterations,depth,order). Optuna: AP, 20 trials/horizon, TPE seed42, persisted complete/failed trial details; одинаковые selection/final blocks.
- Unique output без overwrite; lifecycle failed до fit/config/data; team logging effective params, SHA, features, cutoffs, trajectory, provenance.
- Historical four sources и four aggregate JSON byte-exact, sources .py.txt; hashes/limitations, unknown execution provenance, никакого восстановления отсутствующих trials.
- Main не изменяется и не публикуется; controller authorized named commits и normal push только feat/baseline-pipeline после review, без force/PR.

## Review Focus

- Empty/missing classes or newly mature rows: no fake scores or silent continuation skip.
- Labels crossing folds: withheld until cutoff, identical cuts across tickers.
- Preprocessing and reload: unchanged prices/labels, identical fit/predict transform.
- Invalid config/data before first fit: failed lifecycle and null team metrics, nonzero CLI.
- Historical/smoke/failed evidence: never ordinary best leaderboard; original metrics not clean rerun.

## Компактная спецификация

Compare предоставляет frozen, refit_6, continue_6, refit_12, continue_12 для обоих horizons. Fold predictions делаются до поступления следующего блока; final continuation повторяет ту же training trajectory до train cutoff. Frozen CV использует только initial block, финальная frozen model обучается на зрелом train cutoff. Candidate folds, events, effective params, preprocessing hash/cutoff и total trees сохраняются. AUC выбирает по pooled eligible ROC-AUC, затем final refit. Optuna сохраняет SQLite study по horizon и raw trials с fold metrics/duration/error, final winner использует ровно те же block cuts. Новое качество не утверждается без future full rerun.

### Task 1: Shared engine

**Files:** `src/walkforward.py`, `tests/test_walkforward.py`.
**Interfaces:** `preflight(config,data_path)->dict`, `run(config,data_path,output_dir,*,runs_dir)->Path`; shared `prepare_experiment`, `cross_validate`, `final_fit`, `save_evaluation` for search.

- [x] Write no-fit tests for shared cuts, maturity, cleaner cutoffs, immutable continuation preprocessing and unique lifecycle output; remote-only tests exercise real native fit/reload all modes/horizons/blocks.
- [x] Run no-fit RED with absolute local venv guard; never run fit locally.
- [x] Implement explicit params, mature row selection, shared transform, real pretrain/CPU append, checkpoints and schema-v1 logs.
- [x] Authorized no-fit GREEN and actual remote fit/reload verification completed.

### Task 2: Search and historical evidence

**Files:** `src/experiment_search.py`, `tests/test_experiment_search.py`, `experiments/walkforward-history/`, `requirements.txt`.
**Interfaces:** `run_search(config,data_path,output_dir,*,runs_dir)->Path`, `import_history(history_dir,*,runs_dir)->list[Path]`.

- [x] Write tests for AUC finite tolerance/tie rule, AP, same trajectory, raw trial states/folds and honest history hashes.
- [x] Implement six-candidate sweep and lazy Optuna SQLite study using shared engine; preserve candidate folds and all failures.
- [x] Archive original bytes, manifest limitations/provenance, explicit historical import with unchanged original metrics.
- [x] Verify no-fit and actual remote short successful/failed trial tests; no full studies.

### Task 3: CLI, presets, documentation

**Files:** `scripts/run_experiments.py`, `experiments/compare.json`, `experiments/auc.json`, `experiments/optuna.json`, `README.md`, `experiments/README.md`.
**Interfaces:** compare/auc/optuna subcommands with --config --data --output --runs-dir --horizon --threads, default preflight, explicit --train; history explicit --history-dir --runs-dir.

- [x] Test CLI config-read failure lifecycle and no-fit default before implementation.
- [x] Implement lifecycle before config/data, unique output reservation, explicit train and parameterized paths.
- [x] Document corrected protocol versus historical evidence, common log default, two separate 16-thread horizon processes and no full rerun in this commit.
- [x] Controller read final reports and authorized two named commits plus normal push of feat/baseline-pipeline only; no main merge/push, force or PR.

## Verification result

2026-11-30: fresh static review approved all four P2 fixes. Local guarded no-fit batch 30 passed / 13 remote skips, syntax and all real-data preflights passed without training. Remote targeted engine/search 29 passed, including all 13 native-fit cases. Real-data CPU/GPU compare, two-candidate AUC and two-trial/horizon/block Optuna smoke passed; 28 native checkpoints reproduced all 67,431 saved predictions each, including GPU initial -> CPU append. Four SQLite studies persisted eight COMPLETE trials with 5/11 folds; separate native test proves FAIL persistence. Final full remote suite: 273 passed, 24 warnings, 25.48s. Pre-fit missing dependency and first suite packaging omission were retained as failures, corrected through declared isolated dependencies/new snapshot, not hidden in source. Full 20-trial quality rerun remains out of scope.
