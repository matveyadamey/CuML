"""Read immutable saved predictions once; replay never loads or fits a model."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .labels import sha256
from .metrics import compute_metrics
from .profit import evaluate_profit
from .tracking import jsonable


def average_precision(y, p) -> float | None:
    y = np.asarray(y, dtype=int)
    if not np.any(y == 1):
        return None
    return float(average_precision_score(y, np.asarray(p, dtype=float)))

def eligible_prediction_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a saved prediction table and return its exact eligible rows."""
    required = {'row_id', 'p_up', 'target', 'eligible', 'ticker', 'begin', 'observation_time',
                'target_known_at', 'entry_price', 'exit_price'}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError('missing or empty saved prediction cohort')
    if frame['row_id'].isna().any() or frame['row_id'].duplicated().any():
        raise ValueError('missing or duplicate prediction row_id')
    if frame[['ticker', 'begin']].isna().any().any() or frame.duplicated(['ticker', 'begin']).any():
        raise ValueError('missing or duplicate ticker/begin prediction key')
    eligibility = frame['eligible']
    if eligibility.isna().any():
        raise ValueError('missing eligibility values in saved prediction cohort')
    if pd.api.types.is_bool_dtype(eligibility):
        eligible = eligibility
    else:
        parsed = eligibility.map({True: True, False: False, 'True': True, 'False': False})
        if parsed.isna().any():
            raise ValueError('eligible values must contain only booleans')
        eligible = parsed.astype(bool)
    if not eligible.any():
        raise ValueError('saved prediction cohort has no eligible rows')
    probabilities = pd.to_numeric(frame['p_up'], errors='coerce').to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError('saved prediction probabilities must be finite and in [0, 1]')
    evaluated = frame.loc[eligible].copy()
    targets = pd.to_numeric(evaluated['target'], errors='coerce').to_numpy(dtype=float)
    if not np.isfinite(targets).all() or not np.isin(targets, [0, 1]).all():
        raise ValueError('eligible prediction targets must be finite binary values')
    evaluated['target'] = targets
    evaluated['p_up'] = probabilities[eligible.to_numpy()]
    return evaluated


def evaluate_predictions(path: Path, policies: list[dict]) -> dict:
    path = Path(path)
    frame = pd.read_csv(path)
    evaluated = eligible_prediction_rows(frame)
    targets = evaluated['target'].to_numpy(dtype=float)
    order = np.argsort(evaluated['row_id'].astype(str).to_numpy(), kind='stable')
    ids = evaluated['row_id'].astype(str).to_numpy()[order].tolist()
    id_hash = hashlib.sha256(
        json.dumps(ids, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    ).hexdigest()

    metrics = compute_metrics(targets, evaluated['p_up'].to_numpy())
    metrics['average_precision'] = average_precision(targets, evaluated['p_up'].to_numpy())
    economics = []
    for policy in policies:
        _, summary = evaluate_profit(evaluated, policy)
        if summary['n_signals'] != len(evaluated):
            raise ValueError('economic replay would drop locked prediction rows')
        economics.append({'policy': policy, 'metrics': summary})
    return {
        'rows': len(evaluated), 'evaluated_rows': len(evaluated), 'total_rows': len(frame),
        'evaluated_row_id_sha256': id_hash, 'prediction_sha256': sha256(path),
        'metrics': metrics, 'economics': economics,
    }


def build_report(study_dir: Path, output_dir: Path) -> Path:
    study = Path(study_dir)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    for name in ('config.json', 'protocol.json', 'results.json', 'lifecycle.json'):
        if not (study / name).is_file():
            raise FileNotFoundError(f'missing required study manifest: {study / name}')
    config = json.loads((study / 'config.json').read_text(encoding='utf-8'))
    protocol = json.loads((study / 'protocol.json').read_text(encoding='utf-8'))
    results = json.loads((study / 'results.json').read_text(encoding='utf-8'))
    lifecycle = json.loads((study / 'lifecycle.json').read_text(encoding='utf-8'))
    arms = [arm['name'] for arm in config.get('arms', [])]
    policies = config.get('policies', [{}])
    predictions, missing, failures = [], [], list(results.get('failures', []))
    if lifecycle.get('status') != 'completed' and not failures:
        failures.append({'case': 'study lifecycle', 'error': lifecycle.get('error', lifecycle.get('status', 'incomplete'))})
    recorded = {(item.get('horizon'), item.get('split'), item.get('case'))
                for item in results.get('results', [])}
    failed = {(item.get('horizon'), item.get('split'), item.get('case')) for item in failures}
    splits = ('fold0', 'fold1', 'fold2', 'val')
    cohort_columns = ('ticker', 'begin', 'observation_time', 'target_known_at', 'target',
                      'entry_price', 'exit_price', 'eligible')
    prediction_columns = (*cohort_columns, 'step_time')
    for horizon, split_protocol in protocol.get('cohorts', {}).items():
        for split in splits:
            if split not in split_protocol:
                missing.append(f'{horizon}/{split}: protocol cohort')
                continue
            cohort_path = study / horizon / split / 'cohort.csv'
            if not cohort_path.is_file():
                missing.append(f'{horizon}/{split}: cohort.csv')
                continue
            cohort = pd.read_csv(cohort_path)
            if not {'row_id', *cohort_columns}.issubset(cohort.columns) or cohort.empty:
                raise ValueError(f'invalid locked cohort artifact: {cohort_path}')
            ids = cohort['row_id'].astype(str).tolist()
            expected_hash = hashlib.sha256(
                json.dumps(ids, sort_keys=True, allow_nan=False).encode()
            ).hexdigest()
            if expected_hash != split_protocol[split]['cohort_sha256'] or len(set(ids)) != len(ids):
                raise ValueError(f'locked cohort hash/IDs mismatch: {horizon}/{split}')
            for arm in arms:
                case = f'{horizon}/{split}/{arm}'
                prediction_path = study / horizon / split / arm / 'predictions.csv'
                if not prediction_path.is_file():
                    missing.append(f'{case}: predictions.csv')
                    continue
                saved = pd.read_csv(prediction_path)
                if not {'row_id', *prediction_columns, 'p_up', 'case'}.issubset(saved.columns):
                    raise ValueError(f'incomplete prediction artifact: {prediction_path}')
                if saved['row_id'].isna().any() or saved['row_id'].astype(str).duplicated().any():
                    raise ValueError(f'duplicate or missing prediction row IDs: {case}')
                saved_ids = saved['row_id'].astype(str).tolist()
                if len(saved_ids) != len(ids) or set(saved_ids) != set(ids):
                    raise ValueError(f'prediction IDs differ from locked cohort: {case}')
                if not saved['case'].eq(arm).all():
                    raise ValueError(f'case name differs from registry: {case}')
                reference = cohort.set_index(cohort['row_id'].astype(str))
                observed = saved.set_index(saved['row_id'].astype(str)).loc[ids]
                for column in cohort_columns:
                    left = reference[column].reset_index(drop=True)
                    right = observed[column].reset_index(drop=True)
                    if column in ('begin', 'observation_time', 'target_known_at'):
                        left = pd.to_datetime(left, utc=True, errors='coerce')
                        right = pd.to_datetime(right, utc=True, errors='coerce')
                    if not left.equals(right):
                        raise ValueError(f'prediction {column} differs from locked cohort: {case}')
                step_time = pd.to_datetime(observed['step_time'], utc=True, errors='coerce')
                observation_time = pd.to_datetime(observed['observation_time'], utc=True, errors='coerce')
                if not step_time.equals(observation_time):
                    raise ValueError(f'prediction step_time differs from observation_time: {case}')
                scored = evaluate_predictions(prediction_path, policies)
                predictions.append({'horizon': horizon, 'split': split, 'case': arm,
                                    'artifact': str(prediction_path), **scored})
    for horizon in protocol.get('cohorts', {}):
        for split in splits:
            for arm in arms:
                if (horizon, split, arm) not in recorded and (horizon, split, arm) not in failed:
                    missing.append(f'{horizon}/{split}/{arm}: results.json record')
    expected_cases = len(protocol.get('cohorts', {})) * len(splits) * len(arms)
    complete = (bool(arms) and bool(protocol.get('cohorts')) and not missing and not failures
                and lifecycle.get('status') == 'completed' and lifecycle.get('training_performed') is True
                and len(predictions) == expected_cases)
    val_rows = [row for row in predictions if row['split'] == 'val']
    if complete:
        for horizon in protocol['cohorts']:
            val_cases = [row for row in val_rows if row['horizon'] == horizon]
            baseline_case = next((r for r in val_cases
                                  if r['case'] == 'baseline-reference-current-protocol'), None)
            if (len(val_cases) != len(arms) or baseline_case is None
                    or any(row['metrics']['roc_auc'] is None
                           or not np.isfinite(row['metrics']['roc_auc']) for row in val_cases)):
                complete = False
                break
    baselines = {h: next((r for r in val_rows if r['horizon'] == h and
                          r['case'] == 'baseline-reference-current-protocol'), None)
                 for h in protocol.get('cohorts', {})}
    for row in predictions:
        baseline = baselines.get(row['horizon'])
        base_auc = baseline['metrics']['roc_auc'] if baseline else None
        auc = row['metrics']['roc_auc']
        row['val_roc_auc_delta_vs_baseline'] = (
            auc - base_auc if row['split'] == 'val' and auc is not None and base_auc is not None else None
        )
        for economic in row['economics']:
            baseline_economic = next(
                (item for item in baseline['economics'] if item['policy'] == economic['policy']),
                None,
            ) if baseline and row['split'] == 'val' else None
            base_cem = baseline_economic['metrics']['cem'] if baseline_economic else None
            cem = economic['metrics']['cem']
            economic['baseline_cem'] = base_cem
            economic['cem_delta_vs_baseline'] = (
                cem - base_cem if cem is not None and base_cem is not None else None
            )
    ranking = []
    if complete:
        for horizon in protocol['cohorts']:
            candidates = [r for r in val_rows if r['horizon'] == horizon]
            ranking.append({'horizon': horizon, 'descriptive_val_ranking': sorted(
                ({'case': r['case'], 'roc_auc': r['metrics']['roc_auc']} for r in candidates),
                key=lambda r: (-r['roc_auc'], r['case']))})
    result_data = {
        'predictions': predictions, 'failures': failures,
        'missing_cases': missing, 'complete_fixed_run': complete,
        'selection': 'fixed-run validation ranking only; no HPO/champion claim',
        'descriptive_rankings': ranking, 'training_performed': lifecycle.get('training_performed', False),
    }
    result_path = root / 'replay.json'
    result_path.write_text(json.dumps(jsonable(result_data), indent=2, allow_nan=False), encoding='utf-8')
    lines = ['# Отчёт Stage3: replay сохранённых предсказаний', '',
             f"Статус полного фиксированного запуска: {'полный' if complete else 'НЕПОЛНЫЙ'}.",
             'Метрики пересчитаны по сохранённым CSV предсказаний; скопированные значения из results.json не используются.',
             'Общий победитель исследования не объявляется: HPO и отбор финалиста не выполнены.',
             'Экономика — фиксированные независимые сделки; это не портфельная симуляция.', '']
    for horizon in protocol.get('cohorts', {}):
        baseline = baselines.get(horizon)
        coverage = protocol['cohorts'][horizon].get('val', {}).get('common_rows', 'неизвестно')
        lines.append(f'Зафиксированная общая validation-когорта: {coverage} строк; все arms сверены с cohort.csv по ID и значениям.')
        lines += [f'## Горизонт {horizon}', '',
                  '| Разбиение | Модель | Параметры | ROC-AUC | Δ к baseline на val | AP | Brier | Log loss | Точность | ECE | Строк |',
                  '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for row in predictions:
            if row['horizon'] != horizon:
                continue
            m = row['metrics']
            value = lambda x: '—' if x is None else f'{x:.6f}'
            delta = value(row['val_roc_auc_delta_vs_baseline'])
            settings = next((a.get('params', {}) for a in config['arms'] if a['name'] == row['case']), {})
            settings_text = json.dumps(settings, ensure_ascii=False, sort_keys=True)
            lines.append(f"| {row['split']} | {row['case']} | `{settings_text}` | {value(m['roc_auc'])} | {delta} | "
                         f"{value(m['average_precision'])} | {value(m['brier'])} | {value(m['log_loss'])} | "
                         f"{value(m['accuracy'])} | {value(m['ece'])} | {row['rows']} |")
        lines += ['', '### Экономика по validation-когорте', '',
                  'CEM — средняя денежная прибыль на независимую сделку, не доходность портфеля; при нуле сделок не определён. '
                  'Baseline и абсолютная Δ CEM = CEM − CEM baseline сравниваются на том же горизонте при точно той же политике и издержках; '
                  'процентная Δ не используется, в том числе при отрицательном baseline.',
                  '| Модель | Комиссия, bps/сторона | Проскальзывание, bps/сторона | Сделки | CEM | CEM baseline | Δ CEM | Прибыль, валовая/после издержек | На входной номинал | Оборот |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for row in predictions:
            if row['horizon'] != horizon or row['split'] != 'val':
                continue
            for economic in row['economics']:
                policy, metrics = economic['policy'], economic['metrics']
                trade_rows = ', '.join(str(v) for v in metrics['n_trades']) if isinstance(metrics['n_trades'], list) else str(metrics['n_trades'])
                cem = value(metrics['cem'])
                cost = (policy.get('commission_bps', 0), policy.get('slippage_bps', 0))
                lines.append(
                    f"| {row['case']} | {cost[0]} | {cost[1]} | {trade_rows} | {cem} | "
                    f"{value(economic['baseline_cem'])} | {value(economic['cem_delta_vs_baseline'])} | "
                    f"{value(metrics['cumulative_profit'])} | {value(metrics['profit_per_entry_notional'])} | "
                    f"{value(metrics['profit_per_turnover'])} |"
                )
        if baseline:
            arm_config = next((a for a in config['arms'] if a['name'] == baseline['case']), {})
            lines += ['', f"Baseline parameters: `{json.dumps(arm_config.get('params', {}), ensure_ascii=False, sort_keys=True)}`."]
        lines.append('')
    if missing or failures:
        lines += ['## Неполные случаи и ошибки', '']
        lines += [f'- Отсутствует: {item}' for item in missing]
        lines += [f"- Ошибка {item.get('horizon')}/{item.get('split')}/{item.get('case')}: {item.get('error')}"
                  for item in failures]
        lines.append('')
    (root / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    return result_path
