"""Check by default; training requires explicit --train on the SSH laptop."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import preflight, run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1] / 'baseline.json')
    parser.add_argument('--data', type=Path, required=True, help='Label-free master Parquet')
    parser.add_argument('--output', type=Path, required=True, help='New artifact directory for training; report directory for preflight')
    parser.add_argument('--train', action='store_true', help='Explicitly allow fitting. Use only on the remote laptop.')
    parser.add_argument('--allow-test', action='store_true', help='Permit explicit final test split, never for tuning')
    parser.add_argument('--task-type', choices=['CPU', 'GPU'], help='Override CatBoost full-fit device; append remains CPU')
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding='utf-8'))
    if args.task_type:
        config.setdefault('model_params', {})['task_type'] = args.task_type
    if args.train:
        print('TRAINING ENABLED: CatBoost and configured anomaly estimators will fit.', flush=True)
        result = run(config, args.data, args.output, allow_test=args.allow_test)
        print(f'Artifacts: {result}')
    else:
        report = preflight(config, args.data, allow_test=args.allow_test)
        args.output.mkdir(parents=True, exist_ok=True)
        destination = args.output / 'preflight.json'
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        print(json.dumps({'status': report['status'], 'training_performed': False,
                          'counts': report['counts'], 'base_feature_count': len(report['base_features']),
                          'report': str(destination.resolve())}, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
