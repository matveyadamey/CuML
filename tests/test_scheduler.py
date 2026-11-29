import pandas as pd
import pytest

from src.scheduler import Scheduler


def test_frozen_schedule_trains_once_and_does_not_update():
    steps = list(Scheduler(retrain_every=None, update_every=None, pretrain_window=None).steps('2023-01-01', '2025-01-01'))
    assert [(s.time, s.action, s.train_start) for s in steps] == [(pd.Timestamp('2023-01-01'), 'pretrain', None)]


def test_update_at_refit_boundary_is_not_duplicated():
    scheduler = Scheduler(retrain_every=pd.Timedelta(days=2), update_every=pd.Timedelta(days=1))
    steps = list(scheduler.steps('2023-01-01', '2023-01-05'))
    assert [(s.time.day, s.action) for s in steps] == [(1, 'pretrain'), (2, 'update'), (3, 'pretrain'), (4, 'update')]


@pytest.mark.parametrize('field', ['retrain_every', 'update_every', 'pretrain_window'])
def test_nonpositive_intervals_fail_instead_of_hanging(field):
    scheduler = Scheduler(**{field: pd.Timedelta(0)})
    with pytest.raises(ValueError):
        list(scheduler.steps('2023-01-01', '2024-01-01'))
