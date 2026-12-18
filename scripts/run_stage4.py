"""Run the Stage 4 ensemble pipeline. See docs/STAGE4.md for the protocol."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.stage4.runner import build_arg_parser, load_config, run_mode


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    result = run_mode(args.mode, load_config(args.config), args.data, args.pm,
        args.output, args.run_id, resume=args.resume, junit=args.junit,
        authorize_hpo=args.authorize_hpo, allow_test=args.allow_test)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False, default=str))
    return 0 if result.get('status') in ('COMPLETED', 'AUDIT_READY') else 2


if __name__ == '__main__':
    raise SystemExit(main())
