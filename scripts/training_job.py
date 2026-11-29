"""Run under Windows Task Scheduler; preserve logs, PID and final exit status."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-python', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--job-dir', required=True)
    parser.add_argument('--task-type', choices=['CPU', 'GPU'], default='GPU')
    args = parser.parse_args()
    if os.path.normcase(os.path.realpath(sys.executable)) != os.path.normcase(os.path.realpath(args.expected_python)) or sys.prefix == sys.base_prefix:
        raise RuntimeError('Expected the absolute isolated training interpreter')
    root = Path(__file__).resolve().parents[1]
    job = Path(args.job_dir).resolve()
    job.mkdir(parents=True, exist_ok=False)
    state = {'status': 'starting', 'wrapper_pid': os.getpid(), 'python': sys.executable,
             'started_at': datetime.now(timezone.utc).isoformat(), 'output': args.output}
    def save():
        temporary = job / 'state.tmp'
        temporary.write_text(json.dumps(state, indent=2), encoding='utf-8')
        temporary.replace(job / 'state.json')
    save()
    command = [sys.executable, '-u', str(root/'scripts'/'run_baseline.py'), '--config', args.config,
               '--data', args.data, '--output', args.output, '--train', '--task-type', args.task_type]
    state['command'] = command
    environment = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PROJECT_AUTHOR='stepan')
    try:
        with (job / 'training.log').open('w', encoding='utf-8') as log:
            child = subprocess.Popen(command, cwd=root, shell=False, stdout=log, stderr=subprocess.STDOUT, env=environment)
            state.update(status='running', child_pid=child.pid)
            save()
            code = child.wait()
        state.update(status='completed' if code == 0 else 'failed', exit_code=code)
    except Exception:
        state.update(status='failed', exit_code=1, error=traceback.format_exc())
    state['finished_at'] = datetime.now(timezone.utc).isoformat()
    save()
    return state['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
