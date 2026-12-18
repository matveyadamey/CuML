"""Pure scheduling checks: no estimator or numerical optimizer is fitted."""
from concurrent.futures import ThreadPoolExecutor
import threading

import pytest
from src.stage4.resources import FitBudget


def test_nested_mapping_does_not_submit_and_wait_on_the_same_saturated_pool():
    budget = FitBudget(cpu_threads=2, ram_gib=2)
    def member(x):
        with budget.lease(threads=1, ram_gib=1):
            return x * x
    def model(x):
        return sum(budget.map(member, [x, x + 1]))
    with ThreadPoolExecutor(max_workers=1) as supervisor:
        assert supervisor.submit(budget.map, model, [1, 3]).result(timeout=5) == [5, 25]
    assert budget.snapshot()['leased_threads'] == 0
    assert budget.snapshot()['leased_ram_gib'] == 0


def test_oversized_lease_fails_instead_of_waiting_forever():
    budget = FitBudget(cpu_threads=2, ram_gib=2)
    with pytest.raises(ValueError):
        with budget.lease(threads=3, ram_gib=1):
            raise AssertionError('unreachable')
    with pytest.raises(ValueError):
        with budget.lease(threads=1, ram_gib=3):
            raise AssertionError('unreachable')


def test_mapping_uses_cpu_slots_not_an_artificial_worker_cap():
    budget = FitBudget(cpu_threads=32, ram_gib=16)
    active = 0
    peak = 0
    lock = threading.Lock()
    ready = threading.Barrier(16)

    def task(value):
        nonlocal active, peak
        with budget.lease(threads=1, ram_gib=1):
            with lock:
                active += 1
                peak = max(peak, active)
            ready.wait()
            with lock:
                active -= 1
        return value

    assert budget.map(task, list(range(16))) == list(range(16))
    assert peak > 8


def test_ram_lease_limits_concurrency_without_job_count_cap():
    budget = FitBudget(cpu_threads=32, ram_gib=2)
    active = 0
    peak = 0
    lock = threading.Lock()

    def task(value):
        nonlocal active, peak
        with budget.lease(threads=1, ram_gib=1):
            with lock:
                active += 1
                peak = max(peak, active)
            with lock:
                active -= 1
        return value

    assert budget.map(task, list(range(8))) == list(range(8))
    assert peak <= 2
