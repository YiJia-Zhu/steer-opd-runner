#!/usr/bin/env python3
"""Watch the whole five-GPU pool and run the two prepared OPD quick jobs in order."""

import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from run_opd import hold_launch_lock
from steer_opd.experiment_runtime import timestamp
from steer_opd.resumable_core import ROOT, atomic_json, read_json
from steer_opd.training.paths import training_path, training_output_dir
from steer_opd.training.verl_entry import validate_plan
from steer_opd.training.verl_plan import PAIR


def prepared_run(method):
    config = read_json(ROOT / 'configs/opd' / f'{method}_quick.json')
    run = training_output_dir(config, config['run_name'], PAIR)
    plan_path = run / 'metadata/plan.json'
    plan = read_json(plan_path)
    validate_plan(plan)
    settings = plan['settings']
    if (plan['run_purpose'] != 'quick_training' or plan.get('sv_mode', 'vanilla') != method
            or settings['run_name'] != config['run_name'] or ROOT / plan['output'] != run
            or not settings.get('split_a100_rollout') or [settings['teacher_gpu'], *settings['gpu_pool']] != [0, 1, 2, 3, 4]):
        raise ValueError(f'Prepared {method} quick plan does not match the requested five-card run')
    entries = [ROOT / path for path in plan['implementation_sha256']
               if Path(path).parts[-4:] == ('src', 'steer_opd', 'training', 'verl_entry.py')]
    if len(entries) != 1 or not entries[0].resolve().is_relative_to(ROOT / '.runtime/quick_opd'):
        raise ValueError(f'Missing private runtime for the prepared {method} quick plan')
    return run, plan_path, entries[0].parents[2]


def run_queue(state_dir, idle_seconds, wait_seconds):
    runs = [(method, *prepared_run(method)) for method in ('vanilla', 'dynamic')]
    state = {'pid': os.getpid(), 'started_at': timestamp(), 'idle_seconds_required': idle_seconds,
             'wait_seconds_limit': wait_seconds, 'jobs': []}
    state_dir.mkdir(parents=True, exist_ok=True)
    state_file = state_dir / 'status.json'
    if state_file.exists():
        raise FileExistsError('Use a fresh queue state directory')
    used = 0.0

    def save(status):
        state.update(status=status, updated_at=timestamp(), remaining_wait_seconds=max(0, wait_seconds-used))
        atomic_json(state_file, state)

    with ExitStack() as locks:
        hold_launch_lock(ROOT / '.runtime/opd_quick_queue.lock', locks)
        for _, run, _, _ in runs:
            hold_launch_lock(run / 'metadata/opd_launch.lock', locks)
        for method, run, plan_path, source in runs:
            remaining = math.floor(wait_seconds - used)
            if remaining <= idle_seconds:
                save('timeout')
                return 1
            admission = run / 'shared_gpu_admission' / ('launch_queue_' + uuid.uuid4().hex[:12])
            job = {'method': method, 'run': str(run), 'admission': str(admission), 'status': 'waiting_or_running'}
            state['jobs'].append(job)
            save('active')
            print(f'[{timestamp()}] {method}: waiting for five idle GPUs, budget {remaining}s', flush=True)
            command = [
                sys.executable, '-m', 'steer_opd.training.idle_launch',
                '--gpu-ids', '1,2,3,4', '--teacher-gpu', '0', '--run-dir', str(admission),
                '--wait-seconds', str(remaining), '--idle-seconds', str(idle_seconds),
                '--space-gib', '96', '--', 'env',
                f'PYTHONPATH={source}{os.pathsep}{ROOT / ".runtime/easysteer-plugin"}',
                sys.executable, '-m', 'steer_opd.training.verl_entry',
                '--execute-prepared', str(plan_path), '--formal-start',
            ]
            wait_start = time.monotonic()
            result = subprocess.run(command, cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
            job['exit_code'] = result.returncode
            if not (admission / 'process.json').exists():
                progress = admission / 'queue.json'
                job['status'] = 'timeout' if progress.exists() and read_json(progress)['status'] == 'timeout' else 'admission_failed'
                used += time.monotonic() - wait_start
                save(job['status'])
                return result.returncode or 1
            receipt = read_json(admission / 'process.json')
            used += receipt['queue_wait_seconds']
            job.update(status='completed' if result.returncode == 0 else 'failed',
                       queue_wait_seconds=receipt['queue_wait_seconds'], idle_seconds_at_launch=receipt['idle_seconds'])
            save('active')
    failed = any(job['exit_code'] for job in state['jobs'])
    save('completed_with_failures' if failed else 'completed')
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state-dir', type=Path, required=True)
    parser.add_argument('--idle-seconds', type=int, default=600)
    parser.add_argument('--wait-seconds', type=int, default=12 * 3600)
    args = parser.parse_args()
    if not 0 < args.idle_seconds < args.wait_seconds:
        parser.error('The waiting budget must exceed the positive idle duration')
    raise SystemExit(run_queue(training_path(args.state_dir), args.idle_seconds, args.wait_seconds))


if __name__ == '__main__':
    main()
