"""Export a repaired pretest raw Parquet without changing the published source.

python scripts/correct_source_prefix.py --data published.parquet --output new-prefix \
    --reference-prefix existing-prefix.parquet

Only observation_time < --until (at most 2025-01-01) is materialized. Keep the
complete preceding history: a split without the release anchor is not a source.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Data.Parser.key_rate_availability import correct_key_rate_prefix
from src.data import normalize_timestamp
from src.labels import sha256

PUBLISHED_SHA256 = '72cab430f29f84957faeec038c6138891a07eb30b11443437608cc7c74269534'


def export_prefix(data, output, *, until='2025-01-01', reference_prefix=None,
                  expected_sha256=PUBLISHED_SHA256):
    """Publish a new raw prefix plus a byte-bound correction audit.

    Reference comparison is against the same physical pretest predicate and
    checks all unchanged columns, original candle order, keys and index tickers.
    Raw key-rate fields may differ because the reference may be unrepaired.
    """
    data, output = Path(data).resolve(), Path(output).resolve()
    end = normalize_timestamp(until)
    if end > pd.Timestamp('2025-01-01'):
        raise ValueError('2025+ is closed; --until must not exceed 2025-01-01')
    if output.exists():
        raise FileExistsError('choose a new output directory; source and previous exports are immutable')
    source_hash = sha256(data)
    if source_hash != expected_sha256:
        raise ValueError('source SHA-256 differs from the declared published input')
    import pyarrow as pa
    import pyarrow.parquet as pq
    filters = [('observation_time', '<', end)]
    original_table = pq.read_table(data, filters=filters)
    original_schema = original_table.schema
    original = original_table.to_pandas()
    del original_table
    corrected, audit = correct_key_rate_prefix(original, cutoff=end)
    if list(corrected.columns) != list(original.columns) or not corrected.index.equals(original.index):
        raise ValueError('correction changed source schema/order/index')
    keys = ['ticker', 'begin', 'observation_time']
    if not corrected[keys].equals(original[keys]) or len(corrected) != len(original):
        raise ValueError('correction changed source candle keys or row order')
    mutable = set(audit.get('mutable_columns', []))
    unchanged = [c for c in original if c not in mutable]
    if any(not corrected[c].equals(original[c]) for c in unchanged):
        raise ValueError('correction changed columns outside its declared source scope')
    reference_hash = None
    if reference_prefix is not None:
        reference_path = Path(reference_prefix).resolve()
        reference = pd.read_parquet(reference_path, filters=filters)
        if list(reference.columns) != list(original.columns) or not reference.index.equals(original.index):
            raise ValueError('existing prefix schema/order/index differs from source prefix')
        if not reference[keys].equals(original[keys]) or any(not reference[c].equals(original[c]) for c in unchanged):
            raise ValueError('existing prefix disagrees on candle keys/order or unchanged columns')
        repaired_reference, _ = correct_key_rate_prefix(reference, cutoff=end)
        if any(not repaired_reference[c].equals(corrected[c]) for c in corrected):
            raise ValueError('existing prefix disagrees after the same canonical source correction')
        reference_hash = sha256(reference_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + '-', dir=output.parent))
    try:
        destination = staging / 'corrected.parquet'
        table = pa.Table.from_pandas(corrected, schema=original_schema, preserve_index=False, safe=True)
        pq.write_table(table, destination, compression='zstd')
        del table
        stored_schema = pq.ParquetFile(destination).schema_arrow
        if not stored_schema.equals(original_schema, check_metadata=False):
            raise ValueError('written prefix changed physical source field types')
        readback = pd.read_parquet(destination)
        if list(readback.columns) != list(corrected.columns) or len(readback) != len(corrected):
            raise ValueError('written prefix changed physical columns or row count')
        for column in corrected:
            if not readback[column].reset_index(drop=True).equals(corrected[column].reset_index(drop=True)):
                raise ValueError(f'written prefix changed field values or dtype: {column}')
        report = {
            'source_path': str(data), 'source_sha256': source_hash,
            'output_path': str(output / destination.name), 'output_sha256': sha256(destination),
            'until_exclusive': end.isoformat(), 'test_rows_materialized': 0,
            'reference_prefix_sha256': reference_hash,
            'reference_comparison': 'PASS' if reference_hash else 'NOT_REQUESTED',
            'rows': len(original), 'columns': list(original.columns),
            'original_order_preserved': True, 'index_rows': int(original.ticker.isin(['IMOEX', 'MOEXFN']).sum()),
            'correction': audit, 'training_performed': False,
        }
        (staging / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2,
            allow_nan=False, default=str) + '\n', encoding='utf-8')
        # The original bytes must still be identical immediately before publish.
        if sha256(data) != source_hash:
            raise ValueError('source changed during prefix export')
        os.rename(staging, output)
        return report
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='new directory, never overwritten')
    parser.add_argument('--until', default='2025-01-01', help='exclusive pretest upper bound')
    parser.add_argument('--reference-prefix', type=Path)
    parser.add_argument('--expected-sha256', default=PUBLISHED_SHA256)
    args = parser.parse_args(argv)
    report = export_prefix(args.data, args.output, until=args.until,
        reference_prefix=args.reference_prefix, expected_sha256=args.expected_sha256)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False, default=str))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
