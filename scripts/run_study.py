"""Stage3 preflight by default; --train requires verified remote identity. Replay never fits."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.study import preflight, run, save_json
from src.tracking import RUNS_DIR


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('command', choices=['preflight', 'run', 'search', 'temporal-search', 'finalize', 'diagnostics', 'replay'], nargs='?', default='preflight')
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1] / 'experiments/stage3/core.json')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--study-dir', type=Path)
    parser.add_argument('--runs-dir', type=Path, default=RUNS_DIR)
    parser.add_argument('--horizon', choices=['1d', '1w'], action='append')
    parser.add_argument('--threads', type=int)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--resume', action='store_true', help='resume identical-source persistent search')
    parser.add_argument('--stage2', action='store_true', help='additional declared trials for measured improving top2 configurations/class')
    args = parser.parse_args(argv)
    if args.train and args.command not in ('run', 'search', 'temporal-search', 'finalize', 'diagnostics'):
        parser.error('--train is valid only with run/search/temporal-search/finalize/diagnostics')
    if args.resume and (args.command != 'search' or not args.train):
        parser.error('--resume requires search --train')
    if args.stage2 and not args.resume:
        parser.error('--stage2 requires --resume')
    if args.command == 'finalize' and args.study_dir is None:
        parser.error('finalize requires --study-dir pointing to completed search')
    if args.command == 'replay':
        if args.study_dir is None:
            parser.error('replay requires --study-dir')
        from src.study_report import build_report
        try:
            print(build_report(args.study_dir, args.output))
            return 0
        except Exception as error:
            print(f'Replay failed: {error}', file=sys.stderr)
            return 1
    if args.data is None:
        parser.error('--data required for preflight/run')
    reserved = False
    phase = 'config'
    try:
        # Exclusive reservation precedes config parsing even for --train.
        # `run --train` may resume an interrupted identical run in its own root; every
        # other command still requires a brand-new output directory.
        if not args.resume:
            resume_root = args.command == 'run' and args.train
            args.output.mkdir(parents=True, exist_ok=resume_root)
            reserved = True
            save_json(args.output / 'lifecycle.json', {'status': 'running', 'phase': phase,
                                                     'training_attempted': False, 'training_performed': False})
        from src.study import load_config
        config = load_config(args.config)
        if args.horizon:
            config['horizons'] = args.horizon
        if args.threads is not None:
            config['threads'] = args.threads
        phase = 'training' if args.train else 'preflight'
        if args.train:
            if args.command == 'search':
                from src.study_search import run_search
                run_search(config, args.data, args.output, runs_dir=args.runs_dir, resume=args.resume,
                           stage2=args.stage2, _reserved=reserved)
            elif args.command == 'finalize':
                from src.study_search import run_finalists
                run_finalists(config, args.data, args.output, search_dir=args.study_dir, runs_dir=args.runs_dir, _reserved=True)
            elif args.command == 'temporal-search':
                from src.study_search import run_temporal_search
                run_temporal_search(config, args.data, args.output, runs_dir=args.runs_dir, search_dir=args.study_dir, _reserved=True)
            elif args.command == 'diagnostics':
                from src.study_train_diagnostics import diagnostics
                diagnostics(config, args.data, args.output, _reserved=True)
            else:
                run(config, args.data, args.output, runs_dir=args.runs_dir, _reserved=True)
        else:
            save_json(args.output / 'preflight.json', preflight(config, args.data))
            save_json(args.output / 'lifecycle.json', {'status': 'completed', 'phase': 'preflight',
                                                     'training_attempted': False, 'training_performed': False})
        print(json.dumps({'status': 'completed' if args.train else 'preflight_only_no_training', 'output': str(args.output)}))
        return 0
    except Exception as error:
        if reserved:
            state = json.loads((args.output / 'lifecycle.json').read_text(encoding='utf-8'))
            save_json(args.output / 'lifecycle.json', {**state, 'status': 'failed', 'phase': state.get('phase', phase), 'error': repr(error)})
        print(f'Study failed: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
