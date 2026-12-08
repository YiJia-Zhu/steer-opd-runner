"""Run the matched P0 Vanilla and CompassOPD baselines after the offline audit."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from prepare_training_runtime import prepare
from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.direction_bank import file_sha256
from steer_opd.evaluation_text import response_path, responses_complete
from steer_opd.experiment_runtime import StageCheckpoint
from steer_opd.p0_scoring import conditions
from steer_opd.p0_screen import OUTPUT, REFERENCE, committed_file
from steer_opd.resumable_core import ROOT, atomic_json, digest, read_json
from steer_opd.training.paths import training_output_dir
from steer_opd.training.retention import validate_checkpoint, validate_model_checkpoint
from steer_opd.training.verl_plan import PAIR


CONFIG = ROOT / 'configs/opd/p0_e0.json'
METHODS = {'vanilla': 'traditional_opd', 'compassopd': 'compass_opd'}
EVALUATION_STEPS = (0, 16, 32)


def audit_run(directory, method, alignment, *, defer_evaluation=False):
    plan_path = directory / 'metadata/plan.json'
    plan = read_json(plan_path)
    if (plan['baseline_method'] != method or plan['p0_training']['alignment'] != alignment
            or plan['training_loss']['loss_type'] != METHODS[method]
            or plan['settings']['total_steps'] != EVALUATION_STEPS[-1]
            or plan['p0_training'].get('defer_evaluation', False) != defer_evaluation
            or plan['evaluation']['sample_counts'] != {'MATH-500': 500, 'AIME2025': 480}):
        raise ValueError(f'E0 baseline plan changed: {method}')
    pointer = directory / 'checkpoints/latest_complete.json'
    checkpoint = read_json(pointer)
    final = directory / 'checkpoints/global_step_32'
    if (checkpoint['step'] != EVALUATION_STEPS[-1] or checkpoint['plan_binding'] != plan['binding']
            or checkpoint['receipt_sha256'] != file_sha256(final / 'checkpoint.complete.json')):
        raise ValueError(f'E0 final checkpoint is incomplete: {method}')
    validate_checkpoint(final, plan)
    for step in EVALUATION_STEPS[1:]:
        validate_model_checkpoint(directory / f'checkpoints/global_step_{step}', plan)
    with (directory / 'logs/training_events.jsonl').open() as stream:
        events = [json.loads(line) for line in stream if line.strip()]
    steps = set(range(1, EVALUATION_STEPS[-1] + 1))
    if any({e['step'] for e in events if e['event'] == name} != steps
           for name in ('optimizer_update_committed', 'p0_rollout_health')):
        raise ValueError(f'E0 is missing optimizer or rollout health evidence: {method}')
    metrics, evaluation_proofs = {}, {}
    for step in (() if defer_evaluation else EVALUATION_STEPS):
        if not responses_complete(directory, step):
            raise ValueError(f'E0 evaluation response coverage is incomplete for {method}, step {step}')
        path = directory / f'evaluation/metrics/step_{step}.json'
        values = read_json(path)
        summary = {key: values[key] for key in ('eval/MATH-500/acc', 'eval/AIME2025/avg@16')}
        if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in summary.values()):
            raise ValueError(f'Invalid E0 metrics for {method}, step {step}')
        metrics[str(step)] = summary
        evaluation_proofs[str(step)] = {'metrics_sha256': file_sha256(path),
                                        'responses_sha256': file_sha256(response_path(directory, step))}
    return {'plan_sha256': file_sha256(plan_path), 'checkpoint_sha256': file_sha256(pointer),
            'question_source_sha256': plan['question_source_sha256'], 'output': str(directory.relative_to(ROOT)),
            'optimizer_updates': len(steps), 'metrics': metrics, 'evaluation_proofs': evaluation_proofs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--run', action='store_true')
    parser.add_argument('--defer-evaluation', action='store_true',
                        help='Train and retain checkpoints for later full benchmark evaluation')
    parser.add_argument('--s0', default=os.environ.get('P0_S0_OUTPUT', OUTPUT))
    parser.add_argument('--reference', default=os.environ.get('P0_REFERENCE_MODEL', REFERENCE))
    parser.add_argument('--gpu-id', type=int, default=os.environ.get('GPU_ID', '0'))
    parser.add_argument('--max-response-length', type=int, default=16384,
                        help='Maximum new tokens generated per student training rollout')
    parser.add_argument('--wait-seconds', type=int, default=os.environ.get('P0_GPU_WAIT_SECONDS', '120'))
    args = parser.parse_args()
    s0 = (ROOT / args.s0).resolve()
    reference = (ROOT / args.reference).resolve()
    config_path = CONFIG
    config = read_json(CONFIG)
    if args.defer_evaluation:
        config['p0_training']['defer_evaluation'] = True
    result = None
    if args.run:
        if args.defer_evaluation and not (s0 / 'result/complete.json').is_file():
            result = committed_file(s0 / 'offline_report', 'metrics.json')
            route_one = read_json(result)['route_one']
            if (route_one.keys() != {name for name, _, _, _ in conditions()}
                    or any('unavailable' not in item for item in route_one.values())):
                raise ValueError('S0 has viable steering conditions that still require the teacher AIME gate')
        else:
            result = committed_file(s0 / 'result', 's0.json')
        diagnostic = read_json(result)
        checkpoint_ids = {role: checkpoint_content_id(ROOT / path)
                          for role, path in {'student': config['student'], 'teacher': config['teacher'],
                                             'reference': reference}.items()}
        if checkpoint_ids != diagnostic['model_content_ids']:
            raise ValueError('E0 checkpoints differ from the S0 diagnostic checkpoints')
        alignment = diagnostic['alignment']
        config['p0_training']['alignment'] = alignment
        config_name = 'training_config_deferred.json' if args.defer_evaluation else 'training_config.json'
        config_path = s0 / 'e0' / config_name
        if config_path.is_file() and read_json(config_path) != config:
            raise ValueError('An E0 campaign is already bound to a different training config')
        atomic_json(config_path, config)
    if args.defer_evaluation and not args.run:
        with TemporaryDirectory() as folder:
            config_path = Path(folder) / 'p0_e0.json'
            atomic_json(config_path, config)
            run_methods(args, config, config_path, s0, result, reference)
    else:
        run_methods(args, config, config_path, s0, result, reference)


def run_methods(args, config, config_path, s0, result, reference):
    alignment = config['p0_training']['alignment']
    source = prepare(baseline=True)
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join((str(source), os.environ.get('PYTHONPATH', '')))}
    if not args.run:
        env['CUDA_VISIBLE_DEVICES'] = ''
    records = {}
    for method, loss in METHODS.items():
        length_tag = f'_len{args.max_response_length}' if args.max_response_length != 4096 else ''
        name = f'p0_e0_{method}_n1024_32steps_{alignment}{length_tag}_gpu{args.gpu_id}_v1'
        if args.defer_evaluation:
            name += '_eval_deferred'
        command = [sys.executable, '-m', 'steer_opd.training.verl_entry',
            '--run' if args.run else '--check', '--config', str(config_path), '--loss', loss,
            '--run-name', name, '--gpu-ids', str(args.gpu_id), '--gpu-profile', 'single-gpu-shared',
            '--wait-seconds', str(args.wait_seconds), '--batch-size', '32', '--total-steps', '32', '--evaluation-freq', '16',
            '--save-freq', '16', '--learning-rate', '1e-6', '--max-response-length', str(args.max_response_length),
            '--evaluation-max-response-length', '16384', '--reference-model', str(reference), '--overlap-metrics']
        if not args.run:
            command.append('--plan-only')
        subprocess.run(command, env=env, cwd=ROOT, check=True)
        if args.run:
            directory = ROOT / training_output_dir(config, name, PAIR)
            records[method] = audit_run(directory, method, alignment, defer_evaluation=args.defer_evaluation)
    if args.run:
        if records['vanilla']['question_source_sha256'] != records['compassopd']['question_source_sha256']:
            raise ValueError('E0 baselines used different question pools')
        stage_name = 'training' if args.defer_evaluation else 'result'
        stage = StageCheckpoint(s0 / 'e0' / stage_name, digest({'config': config,
                                's0_sha256': file_sha256(result), 'records': records}))
        if not stage.load():
            path = stage.output / 'e0.json'
            eval_steps = () if args.defer_evaluation else EVALUATION_STEPS
            differences = {}
            for step, metrics in records['compassopd']['metrics'].items():
                vanilla = records['vanilla']['metrics'][step]
                differences[step] = {metric: value - vanilla[metric] for metric, value in metrics.items()}
            changes = {}
            for method, record in records.items():
                changes[method] = {}
                for start, end in zip(eval_steps, eval_steps[1:]):
                    previous = record['metrics'][str(start)]
                    changes[method][f'{start}_to_{end}'] = {
                        metric: value - previous[metric] for metric, value in record['metrics'][str(end)].items()}
            atomic_json(path, {'alignment': alignment, 'methods': records, 'evaluation_steps': eval_steps,
                               'evaluation_deferred': args.defer_evaluation, 's0_input': str(result.relative_to(ROOT)),
                               'compass_minus_vanilla': differences, 'accuracy_changes': changes})
            stage.commit([path], p0_stage='E0_training' if args.defer_evaluation else 'E0',
                         parameter_updates=2 * EVALUATION_STEPS[-1])


if __name__ == '__main__':
    main()
