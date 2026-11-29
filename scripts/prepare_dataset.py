"""Convert corrected hourly prices to binary growth targets; never trains."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.labels import export_labeled_dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path, help='New directory; source is never overwritten')
    args = parser.parse_args(argv)
    output = export_labeled_dataset(args.data, args.output)
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    print(json.dumps({'output': str(output), 'master_rows': manifest['master_rows'],
                      'master_columns': manifest['master_columns'], 'splits': manifest['splits'],
                      'training_performed': False}, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
