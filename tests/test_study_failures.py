"""Pure lifecycle regressions: no model estimator is fitted by these tests."""
import importlib.util
import json
from pathlib import Path

import pytest

from scripts.run_study import main


def test_train_bad_config_journals_before_parsing(tmp_path):
    config = tmp_path / 'bad.json'
    config.write_text('{')
    output = tmp_path / 'run'
    code = main(['run', '--train', '--config', str(config), '--data', str(tmp_path / 'absent.parquet'), '--output', str(output)])
    assert code == 1
    assert (output / 'lifecycle.json').is_file(), 'failed config must have lifecycle before parsing'
    state = json.loads((output / 'lifecycle.json').read_text())
    assert state['status'] == 'failed'
    assert state['training_performed'] is False
    assert state['phase'] == 'config'


def test_failed_root_cli_status_cannot_be_completed():
    import src.study as study
    assert hasattr(study, 'raise_for_failed_run'), 'failed lifecycle must propagate a nonzero CLI result'
    with pytest.raises(RuntimeError, match='failed'):
        study.raise_for_failed_run({'status': 'failed', 'fit_completed': 1})


def test_completed_subfit_before_save_failure_is_retained(tmp_path):
    from src.study_models import fit_event
    from src import study
    assert hasattr(study, 'fit_journal_summary'), 'aggregate actual fit boundary events'
    path = tmp_path / 'fit-events.jsonl'
    fit_event({'events_path': str(path)}, 'first-actual-fit', lambda: 7)
    with pytest.raises(ValueError):
        fit_event({'events_path': str(path)}, 'second-partial-fit', lambda: (_ for _ in ()).throw(ValueError('native-fit-failed')))
    summary = study.fit_journal_summary(tmp_path)
    assert summary == {'training_attempted': True, 'training_performed': True, 'fit_started': 2, 'fit_completed': 1, 'fit_failed': 1}
