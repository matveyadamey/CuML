"""Pure ranking/journal tests: never start Optuna or estimator optimization."""
import importlib.util
import math

import pytest


def search():
    assert importlib.util.find_spec('src.study_search') is not None, 'persistent search protocol missing'
    from src import study_search
    return study_search


def test_undefined_auc_never_wins():
    m = search()
    with pytest.raises(ValueError, match='undefined'):
        m.finite_auc({'roc_auc': None})
    with pytest.raises(ValueError, match='undefined'):
        m.finite_auc({'roc_auc': math.nan})
    assert m.finite_auc({'roc_auc': .51}) == .51


def test_seed_selection_not_best_val_seed():
    m = search()
    candidates = [{'case': 'seed-lucky', 'seed': 1729, 'roc_auc': .99, 'complexity': 1, 'registry_order': 0},
                  {'case': 'simple', 'seed': 42, 'roc_auc': .6000001, 'complexity': 1, 'registry_order': 1},
                  {'case': 'complex', 'seed': 42, 'roc_auc': .6000002, 'complexity': 10, 'registry_order': 0}]
    assert m.choose_winner(candidates)['case'] == 'simple'


def test_every_trial_journal_retains_fold_error(tmp_path):
    m = search()
    ledger = m.TrialLedger(tmp_path / 'ledger.sqlite')
    ledger.start('1d/catboost', 3, {'depth': 6})
    ledger.fold('1d/catboost', 3, 0, rows=100, duration=2.5, metrics=None, error='convergence')
    ledger.finish('1d/catboost', 3, 'failed', error='convergence')
    entry = ledger.read('1d/catboost', 3)
    assert entry['status'] == 'failed'
    assert entry['folds'] == [{'fold': 0, 'rows': 100, 'duration_sec': 2.5, 'metrics': None, 'error': 'convergence'}]


def test_final_selection_can_choose_saved_audit_calibrated_and_stack_predictions(tmp_path):
    import json
    import pandas as pd
    m = search()
    assert hasattr(m, 'final_candidates'), 'final selection must consume actual calibrated/meta probability artifacts'
    times = pd.date_range('2023-01-02T10:00', periods=4, freq='D')
    raw = pd.DataFrame({'row_id': ['a', 'b', 'c', 'd'], 'ticker': 'SBER', 'begin': times,
                        'observation_time': times + pd.Timedelta(hours=1),
                        'target_known_at': times + pd.Timedelta(days=1), 'target': [0, 1, 0, 1],
                        'entry_price': 100., 'exit_price': [99., 101., 99., 101.], 'eligible': True,
                        'p_up': [.2, .4, .6, .8]})
    base = tmp_path / '1d' / 'val' / 'linear'
    base.mkdir(parents=True)
    raw.to_csv(base / 'predictions.csv', index=False)
    variants = []
    for arm, method, probabilities, chosen in [
            ('linear', 'isotonic', [.1, .2, .2, .9], True),
            ('linear', 'platt', [.1, .9, .2, .8], False),
            ('heterogeneous', 'stack', [.1, .9, .2, .8], True)]:
        path = tmp_path / 'calibration' / '1d' / arm / method
        path.mkdir(parents=True)
        raw.assign(p_up=probabilities).to_csv(path / 'predictions.csv', index=False)
        variants.append({'horizon': '1d', 'arm': arm, 'method': method,
                         'chosen_on_audit': chosen, 'artifact': str(path.relative_to(tmp_path)),
                         'base_model': '1d/val/linear/model', 'members': ['linear']})
    (tmp_path / 'calibration' / 'manifest.json').write_text(json.dumps({'variants': variants}))
    config = {'horizons': ['1d'], 'policies': [{}],
              'arms': [{'name': 'linear', 'family': 'logistic', 'params': {'seed': 42},
                        'inner_selection': {'complexity': 1, 'registry_order': 0}}]}
    candidates = m.final_candidates(tmp_path, config, '1d')
    assert {c['case'] for c in candidates} == {'linear', 'linear/isotonic', 'heterogeneous/stack'}
    winner = m.choose_winner(candidates)
    assert winner['case'] == 'heterogeneous/stack'
    assert winner['roc_auc'] == 1.
    assert winner['prediction_artifact'] == 'calibration/1d/heterogeneous/stack/predictions.csv'
    assert winner['checkpoint']['members'][0]['model'] == '1d/val/linear/model'
    # Same IDs but different target cannot quietly enter champion selection.
    broken = raw.assign(p_up=[.1, .9, .2, .8], target=[1, 0, 1, 0])
    broken.to_csv(tmp_path / winner['prediction_artifact'], index=False)
    with pytest.raises(ValueError, match='cohort'):
        m.final_candidates(tmp_path, config, '1d')


def test_finalizer_rejects_stale_search_identity_before_using_selected_params(tmp_path):
    import json
    m = search()
    assert hasattr(m, 'validate_search_identity'), 'finalizer must reject stale source/data/config/protocol selection'
    config = {'arms': [{'name': 'linear', 'family': 'logistic', 'params': {'C': 1.}}]}
    identity = m.search_identity(config)
    (tmp_path / 'identity.json').write_text(json.dumps(identity))
    m.validate_search_identity(tmp_path, config)
    changed = {'arms': [{'name': 'linear', 'family': 'logistic', 'params': {'C': 10.}}]}
    with pytest.raises(ValueError, match='identity'):
        m.validate_search_identity(tmp_path, changed)
    identity['protocol'] = 'old-protocol'
    (tmp_path / 'identity.json').write_text(json.dumps(identity))
    with pytest.raises(ValueError, match='identity'):
        m.validate_search_identity(tmp_path, config)
