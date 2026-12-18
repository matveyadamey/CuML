"""Сравнение RP-GCN, MLP и CatBoost на val 2023–2024. Без --train только подготовка выборок."""
import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def run(args, state):
    import torch
    from src.data import HORIZONS
    from src.labels import sha256
    from src.metrics import compute_metrics
    from src.profit import evaluate_profit
    from src.rp_experiment import (BATCH, SEED, START, END, cat_params, dataset,
                                   fit_catboost, fit_network, load_selection, network_device)
    from src.rp_gcn import (DELAY, EDGE_FEATURES, NODE_FEATURES, QUANTILE,
                            VARIANTS, WINDOW)
    from src.tracking import log_run

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = network_device(args.device)
    gpu = torch.cuda.get_device_name(device) if device.type == 'cuda' else None
    print(f'RP-GCN/MLP: {device} ({gpu or "CPU"}); CatBoost: CPU', flush=True)
    state['network_device'] = str(device)
    save(args.output / 'state.json', state)
    epochs = 2 if args.quick else 30
    output = args.output
    digest = sha256(args.data)
    source = [Path(__file__), ROOT / 'src/rp_gcn.py', ROOT / 'src/rp_experiment.py']
    policy = dict(threshold=.6, commission_bps=5, slippage_bps=5)
    arms = ['catboost_returns', 'catboost_full', 'full', 'mlp',
            *(name for name in VARIANTS if name not in ('full', 'mlp'))]
    manifest = dict(data_sha256=digest, source_sha256={p.name: sha256(p) for p in source},
                    start=str(START), end=str(END), quick=args.quick, train=args.train,
                    threads=args.threads, seed=SEED, policy=policy, arms=arms,
                    requested_device=args.device, network_device=str(device), gpu=gpu,
                    torch_version=torch.__version__, cuda_version=torch.version.cuda,
                    window=WINDOW, delay=DELAY, quantile=QUANTILE, epochs=epochs,
                    batch_size=BATCH, edge_features=EDGE_FEATURES, node_features=NODE_FEATURES,
                    catboost=cat_params(args.quick, args.threads),
                    variants={k: asdict(v) for k, v in VARIANTS.items()}, counts={})
    save(output / 'manifest.json', manifest)
    frame = load_selection(args.data)
    results = []
    for horizon in HORIZONS:
        data = dataset(frame, horizon, args.quick)
        counts = dict(train=len(data.train), val=len(data.val), tickers=data.predictions.ticker.nunique())
        manifest['counts'][horizon] = counts
        save(output / 'manifest.json', manifest)
        print(horizon, counts, flush=True)
        folder = output / horizon
        folder.mkdir()
        save(folder / 'scaler.json', data.scaler)
        data.predictions.to_parquet(folder / 'cohort.parquet', index=False)
        if not args.train:
            continue
        neural_data = data.to(device)
        for name in arms:
            started = time.monotonic()
            case = folder / name
            case.mkdir()
            state.update(horizon=horizon, arm=name, epoch=0, loss=None)
            save(output / 'state.json', state)
            print(f'{horizon}/{name} started', flush=True)

            def progress(epoch, loss):
                state.update(epoch=epoch, loss=loss)
                save(output / 'state.json', state)
                print(f'{horizon}/{name} epoch {epoch}/{epochs} loss={loss:.7f}', flush=True)

            if name in VARIANTS:
                params = dict(**manifest['variants'][name], epochs=epochs, batch_size=BATCH,
                              seed=SEED, learning_rate=.001, weight_decay=.0001, device=str(device))
                probabilities = fit_network(neural_data, name, epochs, case, progress)
                family = 'rp_gcn' if VARIANTS[name].graph else 'mlp'
                features = NODE_FEATURES if VARIANTS[name].expanded else NODE_FEATURES[:2]
            else:
                params = manifest['catboost']
                probabilities = fit_catboost(data, name == 'catboost_full', params, case)
                family = 'catboost'
                features = ['128 log returns']
                if name == 'catboost_full':
                    features += ['last and mean: ' + c for c in NODE_FEATURES[2:]]
            predictions = data.predictions.assign(p_up=probabilities)
            metrics = compute_metrics(predictions.target, probabilities)
            _, financial = evaluate_profit(predictions, policy)
            for key in ('n_trades', 'cem', 'profit_per_entry_notional'):
                metrics[key] = financial[key]
            predictions.to_parquet(case / 'predictions.parquet', index=False)
            duration = time.monotonic() - started
            log_run(family, horizon, 'val', metrics, params=params, features=list(features),
                    data_version=digest, duration_sec=duration, runs_dir=output / 'runs',
                    tags=[name, 'quick' if args.quick else 'full-run'], extra=dict(counts=counts, policy=policy))
            results.append(dict(horizon=horizon, arm=name, **metrics, seconds=round(duration, 2)))
            save(output / 'comparison.json', results)
            state['completed_cases'] = len(results)
            print(f"{horizon}/{name}: ROC-AUC={metrics['roc_auc']:.5f}, {duration:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'Data/DatasetLocal/feature_store_v2/moex_banks_v2_feature_store.parquet')
    parser.add_argument('--output', type=Path, required=True, help='Новая папка результатов')
    parser.add_argument('--threads', type=int, choices=range(1, 9), default=2)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto',
                        help='RP-GCN и MLP: auto выбирает CUDA при наличии, иначе CPU. CatBoost всегда на CPU.')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--quick', action='store_true', help='2048/1024 окон, 2 эпохи, 80 деревьев')
    args = parser.parse_args()
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = str(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    state = dict(status='running', pid=os.getpid(), completed_cases=0)
    path = args.output / 'state.json'
    save(path, state)
    try:
        run(args, state)
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    else:
        state.update(status='completed' if args.train else 'preflight')
    finally:
        save(path, state)


if __name__ == '__main__':
    main()
