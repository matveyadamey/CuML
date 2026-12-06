"""Pure graph/window tests; neural fit/reload tests must run only remotely."""
import importlib.util
import numpy as np
import pandas as pd
import pytest


def graph():
    assert importlib.util.find_spec('src.rp_gcn') is not None, 'actual recurrence graph implementation missing'
    from src import rp_gcn
    return rp_gcn


def test_graph_windows_never_cross_future_or_partition():
    m = graph()
    f = pd.DataFrame({'ticker': ['A'] * 5 + ['B'] * 3, 'begin': list(pd.date_range('2023-01-01', periods=5)) + list(pd.date_range('2023-01-01', periods=3)),
                      '_s3_raw_close': [100., 101., 99., 102., 105., 1., 2., 3.]})
    windows = m.window_positions(f, 3)
    assert windows.tolist() == [[0, 1, 2], [1, 2, 3], [2, 3, 4], [5, 6, 7]]
    subset = f.iloc[2:5]
    assert m.window_positions(subset, 3).tolist() == [[0, 1, 2]]
    state, adjacency = m.recurrence_graph(np.array([[0., 1., 0., 2.]]), delay=1, quantile=.3, adjacency='binary')
    altered, _ = m.recurrence_graph(np.array([[0., 1., 0., 2.], [1e6, 4., 7., 8.]]), delay=1, quantile=.3, adjacency='binary')
    np.testing.assert_array_equal(state, altered[:1])


def test_binary_weighted_graph_are_real_distinct_arms():
    m = graph()
    values = np.array([[0., .1, .3, 1., -.2]])
    nodes, binary = m.recurrence_graph(values, delay=1, quantile=.6, adjacency='binary')
    _, weighted = m.recurrence_graph(values, delay=1, quantile=.6, adjacency='weighted')
    assert nodes.shape == (1, 4, 2)
    assert binary.shape == weighted.shape == (1, 4, 4)
    assert not np.allclose(binary, weighted)
    assert np.isfinite(weighted).all()
    np.testing.assert_allclose(weighted, weighted.transpose(0, 2, 1))


def test_graph_fit_guard_runs_without_importing_torch(tmp_path):
    m = graph()
    with pytest.raises(RuntimeError, match='remote'):
        m.fit_graph(pd.DataFrame(), [], '1d', {}, tmp_path / 'model')
    assert not (tmp_path / 'model').exists()
