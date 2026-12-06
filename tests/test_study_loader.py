"""No-fit actual Parquet read: a test marker cannot enter application selection rows."""
import pandas as pd

from src.labels import sha256
from src.study import load_selection


def test_test_rows_not_loaded_for_selection(tmp_path):
    times = pd.to_datetime(['2024-12-27T10:00', '2024-12-30T10:00', '2024-12-31T10:00', '2025-01-02T10:00'])
    raw = pd.DataFrame({'ticker': 'SBER', 'begin': times, 'observation_time': times + pd.Timedelta(hours=1),
                        'close': [100., 101., 102., 999999.], 'future_marker': [0, 0, 0, 1]})
    path = tmp_path / 'with-test-marker.parquet'
    raw.to_parquet(path, index=False)
    selected = load_selection(path, expected_sha=sha256(path))
    assert len(selected) == 3
    assert selected.future_marker.tolist() == [0, 0, 0]
    assert selected.observation_time.max() == pd.Timestamp('2024-12-31T11:00')
    assert selected.target_status_1d.tolist() == ['OK', 'OK', 'UNAVAILABLE']
    assert selected.target_price_1d.dropna().tolist() == [101., 102.]
