""
import argparse
import fcntl
import hashlib
import json
from os.path import relpath
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'src/rt_core'
EVAL_PATCH = ROOT / 'runtime/engine/eval_io.patch'
BASELINE_PATCH = ROOT / 'runtime/base/base_train.patch'
DYNAMIC_SV_PATCH = ROOT / 'runtime/engine/batch_cal.patch'
ACTOR_PATCH = ROOT / 'runtime/engine/linear_bwd.patch'
QUICK_PATCH = ROOT / 'runtime/engine/fast_mode.patch'


def contents(directory):
    return {
        str(path.relative_to(directory)): (
            str(path.readlink()) if path.is_symlink() else hashlib.sha256(path.read_bytes()).hexdigest()
        )
        for path in directory.rglob('*') if path.suffix in {'.py', '.yaml'}
    }


def prepare(*, baseline=False, mode_b_rt=False, quick=False, extend=False, external_evaluation=False,
            batch_rule=False):
    if batch_rule and (baseline or not mode_b_rt):
        raise ValueError('Rule-D requires the in-batch grading runtime')
    cache_name = 'mode_a_rt' if baseline else 'engine'
    cache = ROOT / '.runtime' / ('fast_rt' if quick else cache_name)
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as temporary:
        build = Path(temporary) / 'build'
        package = build / 'src/rt_core'
        package.mkdir(parents=True)
        shutil.copytree(PACKAGE / 'engine', package / 'engine', ignore=shutil.ignore_patterns('__pycache__'))
        private_modules = ('runtime_util.py', 'eval_records.py')
        for name in private_modules:
            shutil.copyfile(PACKAGE / name, package / name)

        patches = [EVAL_PATCH]
        if baseline:
            patches.append(BASELINE_PATCH)
        if mode_b_rt:
            patches.append(DYNAMIC_SV_PATCH)
            shutil.copyfile(DYNAMIC_SV_PATCH.with_name('batch_cal.py'), package / 'engine' / 'batch_cal.py')
        if batch_rule:
            patches.append(DYNAMIC_SV_PATCH.with_name('batch_rule.patch'))
            shutil.copyfile(DYNAMIC_SV_PATCH.with_name('batch_rule.py'), package / 'engine' / 'batch_rule.py')
        if baseline or mode_b_rt:
            patches.append(ACTOR_PATCH)
            shutil.copyfile(ACTOR_PATCH.with_suffix('.py'), package / 'engine' / 'linear_bwd.py')
        if quick:
            patches.append(QUICK_PATCH)
        if extend or external_evaluation:
            if quick or not (baseline or mode_b_rt):
                raise ValueError('External evaluation requires formal vanilla or dynamic RT')
            patches.append(ROOT / 'runtime/engine/eval_sep.patch')
        if extend:
            patches.append(ROOT / 'runtime/engine/continue_run.patch')
        for patch in patches:
            subprocess.run(['patch', '--batch', '--forward', '--fuzz=0', '--no-backup-if-mismatch',
                            '-s', '-p1', '-i', str(patch)], cwd=build, check=True)

        published_package = cache / build.name / package.relative_to(build)
        for source in PACKAGE.glob('*.py'):
            if source.name not in private_modules:
                (package / source.name).symlink_to(relpath(source, published_package))

        files = contents(build)
        identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        target = cache / identity
        with (cache / 'publish.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.exists():
                if contents(target) != files:
                    raise ValueError(f'Frozen training runtime source changed at {target}')
            else:
                build.rename(target)
    return target / 'src'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    role = parser.add_mutually_exclusive_group()
    role.add_argument('--mode-a', action='store_true')
    role.add_argument('--mode-b', action='store_true')
    parser.add_argument('--fast', action='store_true')
    args = parser.parse_args()
    print(prepare(baseline=args.mode_a, mode_b_rt=args.mode_b, quick=args.fast))
