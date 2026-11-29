"""Do not let a plain pytest invocation train on the preparation laptop."""
import pytest


def pytest_addoption(parser):
    parser.addoption('--allow-training', action='store_true', default=False,
                     help='Run estimator-fit tests; use only on the remote training laptop')


def pytest_collection_modifyitems(config, items):
    if config.getoption('--allow-training'):
        return
    remote_files = {'test_models.py', 'test_validation.py', 'test_anomalies.py'}
    skip = pytest.mark.skip(reason='Training forbidden locally; remote pytest --allow-training required')
    for item in items:
        if item.path.name in remote_files or 'ml_pipeline_v2' in item.path.parts or item.get_closest_marker('training'):
            item.add_marker(skip)
