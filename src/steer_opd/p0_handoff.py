"""Check the frozen inputs before handing the P0 GPU from sampling to S0."""
import argparse
import json
from pathlib import Path

from safetensors import SafetensorError, safe_open

from steer_opd.p0_reference import reference_identity
from steer_opd.p0_screen import AUDIT_COUNT, FIT_COUNT, SEEDS, committed_file
from steer_opd.resumable_core import ROOT, read_json


def checkpoint_ready(folder):
    if not all((folder / name).is_file() for name in ('config.json', 'tokenizer.json')):
        return False
    try:
        index = folder / 'model.safetensors.index.json'
        shards = {}
        if index.is_file():
            for tensor, shard in read_json(index)['weight_map'].items():
                shards.setdefault(shard, set()).add(tensor)
        else:
            shards['model.safetensors'] = None
        for name, expected in shards.items():
            path = folder / name
            if not path.is_file():
                return False
            with safe_open(path, framework='pt', device='cpu') as weights:
                keys = set(weights.keys())
                if not keys or (expected is not None and keys != expected):
                    return False
        return bool(shards)
    except (FileNotFoundError, SafetensorError, json.JSONDecodeError):
        return False


def graded_receipt(folder, filename, **counts):
    receipt_path = folder / 'complete.json'
    if not receipt_path.is_file():
        return False
    receipt = read_json(receipt_path)
    if any(receipt.get(key) != value for key, value in counts.items()):
        raise ValueError(f'Committed P0 sample counts differ from the fixed protocol: {receipt_path}')
    committed_file(folder, filename)
    return True


def readiness(teacher_cache, output, reference):
    teacher = graded_receipt(teacher_cache / 'graded', 'references.json', questions=1024)
    if teacher:
        frozen = read_json(teacher_cache / 'identity.json')
        if any(frozen.get(key) != value for key, value in reference_identity().items()):
            raise ValueError('Committed teacher references differ from the current P0 reference protocol')
    questions = FIT_COUNT + AUDIT_COUNT
    student = graded_receipt(output / 'graded', 'rollouts.json', questions=questions, rollouts=questions * len(SEEDS))
    return {'teacher_cache_ready': teacher, 'student_rollouts_ready': student,
            'reference_checkpoint_ready': checkpoint_ready(reference), 'reference': str(reference),
            's0_output': str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher-cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--for-run', action='store_true')
    args = parser.parse_args()
    status = readiness((ROOT / args.teacher_cache).resolve(), (ROOT / args.output).resolve(),
                       (ROOT / args.reference).resolve())
    if args.for_run:
        if not status['teacher_cache_ready'] or not status['reference_checkpoint_ready']:
            raise SystemExit(f'S0 is waiting for completed inputs: {json.dumps(status)}')
        print('reuse_student' if status['student_rollouts_ready'] else 'sample_student')
    else:
        print(json.dumps(status, indent=2))


if __name__ == '__main__':
    main()
