"""Rebuild the five result tables from aggregate scores, without loading model data."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile


REPORT = Path(__file__).resolve().parents[1] / 'notebooks/stepan/CuML_Stage4_Ensembles_Final.zip'
MAIN = 'CuML_Stage4_Ensembles_Metrics.csv'
HISTORY = 'implementation_comparison.csv'
QUALITY = ('average_precision', 'accuracy', 'precision', 'recall', 'f1', 'brier', 'log_loss', 'ece')
SLICE_QUALITY = ('roc_auc', 'average_precision', 'accuracy', 'f1', 'precision', 'recall', 'brier', 'log_loss', 'ece')


def as_csv(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8-sig')


def summary(name, model, split, score, chosen):
    state = model['weights']['state']
    econ = score['economics']['5+5bps']
    classification = score['classification']
    low, high = score['uncertainty']['ci95']
    return {
        'ensemble': name, 'horizon': model['horizon'], 'group': model['group'], 'split': split,
        'selected_before_test': chosen, 'input_count': len(model['columns']),
        'observations': score['total_predictions'], 'scored': score['n_rows'],
        'pending': score['n_pending'], 'missing': score['n_missing'], 'coverage': score['coverage'],
        'positives': classification['n_positive'], 'negatives': classification['n_negative'],
        'mean_cv_roc_auc': score.get('mean_fold_roc_auc'), 'pooled_roc_auc': score['roc_auc'],
        'ci95_lower': low, 'ci95_upper': high, **{k: score[k] for k in QUALITY},
        **classification['confusion'], **{'n_' + k: v for k, v in score['directions'].items()},
        'n_trades': econ['n_trades'], 'trade_coverage': econ['trade_coverage'],
        'cem_0+0bps': score['economics']['0+0bps']['cem'], 'cem_5+5bps': econ['cem'],
        'cem_10+10bps': score['economics']['10+10bps']['cem'], 'win_rate_5+5bps': econ['win_rate'],
        'gross_profit': econ['gross_profit'], 'cost_5+5bps': econ['cost'],
        'total_profit_5+5bps': econ['cumulative_profit'], 'notional': econ['entry_notional'],
        'turnover': econ['turnover'], 'profit_per_turnover': econ['profit_per_turnover'],
        'average_probability': score['probability']['mean'], 'n_unique_probabilities': score['probability']['distinct'],
        'degree': state['degree'], 'C': state['C'], 'rho': state['rho'],
        'stop_reason': state['diagnostics']['stop_reason'], 'nonzero_coef': sum(v != 0 for v in state['coef']),
        'cohort_sha256': score['cohort']['row_id_sha256'], 'predictions_sha256': score['prediction_sha256'],
        'frozen_meta_sha256': model['model_sha256'],
    }


def tables(report):
    metrics, slices, calibration, trials, pairs = [], [], [], [], []
    for name, model in sorted(report['models'].items()):
        horizon = model['horizon']
        chosen = name == report['selection']['winners'][horizon]
        for split in ('validation', 'test'):
            score = model['scores'][split]
            metrics.append(summary(name, model, split, score, chosen))
            ident = {'ensemble': name, 'horizon': horizon, 'split': split}
            for dimension, levels in score['slices'].items():
                for level, block in levels.items():
                    econ = block['economics']['5+5bps']
                    slices.append({**ident, 'dimension': dimension, 'level': level, 'rows': block['n_rows'],
                                   **{k: block['classification'].get(k) for k in SLICE_QUALITY},
                                   'n_trades': econ['n_trades'], 'cem_5+5bps': econ['cem'],
                                   'profit_5+5bps': econ['cumulative_profit']})
            calibration.extend({**ident, **bucket} for bucket in score['classification']['reliability'])
        for trial in model['trials']:
            trials.append({'ensemble': name, 'trial': trial['trial'], 'selected': trial['trial'] == model['selected_trial'],
                           **trial['params'], 'mean_cv_auc': trial['mean_auc'],
                           **{f'auc_Q{i}': v for i, v in enumerate(trial['fold_auc'], 1)}})
    for split, comparisons in report['comparisons'].items():
        for pair in comparisons.values():
            lo, hi = pair['ci95_delta_pooled_auc']
            pairs.append({'split': split, 'plain': pair['plain'], 'pm': pair['pm'],
                          'delta_pooled_auc': pair['delta_pooled_auc'], 'paired_ci95_lower': lo,
                          'paired_ci95_upper': hi, 'delta_cem_5+5': pair['delta_cem_5_5']})
    if report['scope'] != 'ensemble_only' or (len(metrics), len(pairs), len(trials)) != (32, 16, 48):
        raise ValueError('incomplete ensemble report')
    return {MAIN: as_csv(metrics), 'slices.csv': as_csv(slices), 'calibration.csv': as_csv(calibration),
            'polymarket_pairs.csv': as_csv(pairs), 'meta_validation_trials.csv': as_csv(trials)}


def export(archive, output):
    with ZipFile(archive) as bundle:
        hashes = json.loads(bundle.read('checksums.json'))
        if sorted(bundle.namelist()) != sorted([*hashes, 'checksums.json']):
            raise ValueError('archive entries differ from the checksum index')
        for name, expected in hashes.items():
            with bundle.open(name) as source:
                if hashlib.file_digest(source, 'sha256').hexdigest() != expected:
                    raise ValueError(f'checksum mismatch: {name}')
        files = tables(json.loads(bundle.read('metrics.json')))
        for name, data in files.items():
            if data != bundle.read(name):
                raise ValueError(f'CSV differs from aggregate results: {name}')
        files[HISTORY] = bundle.read(HISTORY)
    output.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        (output / name).write_bytes(data)
    return len(files)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=REPORT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(f'{export(args.archive, args.output)} CSV: {args.output}')
