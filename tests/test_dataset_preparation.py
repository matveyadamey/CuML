import hashlib
import json

import pandas as pd

from src.labels import export_labeled_dataset


def test_export_preserves_source_and_purges_cross_period_labels(tmp_path):
    rows = []
    for i, day in enumerate(['2022-12-28', '2022-12-29', '2022-12-30', '2023-01-03', '2023-01-04', '2023-01-05']):
        for ticker in ['SBER', 'IMOEX']:
            rows.append({'ticker': ticker, 'begin': pd.Timestamp(day) + pd.Timedelta(hours=12), 'close': 100 + i % 2})
    source = tmp_path / 'source.parquet'
    pd.DataFrame(rows).to_parquet(source)
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    output = export_labeled_dataset(source, tmp_path / 'labels')
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    master = pd.read_parquet(output / 'labeled.parquet')
    assert len(master) == len(rows)
    assert master.loc[master.begin.eq(pd.Timestamp('2023-01-05 12:00')), 'target_dir_1d'].isna().all()
    train = pd.read_parquet(output / 'train_1d.parquet')
    assert train.ticker.eq('SBER').all()
    assert train.target_known_at_1d.le(pd.Timestamp('2023-01-01')).all()
    assert set(train.target_dir_1d) == {0, 1}
    assert not train.begin.eq(pd.Timestamp('2022-12-30 12:00')).any()
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['source_sha256'] == before
    assert manifest['training_performed'] is False
