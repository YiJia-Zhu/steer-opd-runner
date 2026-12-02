#!/usr/bin/env python3
"""Preview, prepare, or launch an OPD recipe from a JSON file."""

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from prepare_training_runtime import prepare
from steer_opd.generation_policy import student_sampling
from steer_opd.training.verl_plan import DEDICATED_GPU_PROFILES


ROOT = Path(__file__).resolve().parents[1]
TRAINER = (sys.executable, '-m', 'steer_opd.training.verl_entry')


def validate_config(config):
    method, schedule = config['method'], config['schedule']
    if method not in ('vanilla', 'dynamic', 'static') or schedule not in ('quick', 'formal'):
        raise ValueError('Expected method vanilla, dynamic, or static and schedule quick or formal')
    training, evaluation = config['training'], config['evaluation']
    sampling = config['sampling'] if method == 'static' else config['student_sampling']
    if method != 'static':
        paths = (config['student'], config['teacher'], config['input_data_dir'],
                 *(config['tokenizer_paths'][role] for role in ('student', 'teacher')))
        if any(not isinstance(path, str) or not path.strip() for path in paths):
            raise ValueError('OPD requires paths for both model weights, both tokenizers, and the training question pool')
        context = config['teacher_scoring']['max_context_tokens']
        if type(context) is not int or context < 1:
            raise ValueError('teacher_scoring.max_context_tokens must be a positive integer')
    expected_sampling = student_sampling({'presence_penalty': sampling['presence_penalty']})
    if any(sampling[key] != expected for key, expected in expected_sampling.items()):
        raise ValueError('Sampling must match the OPD rollout protocol (temperature 0.7, top_p 0.8, top_k 20)')
    if (training['loss'], training['rollouts_per_question'], training['seed']) != ('traditional_opd', 4, 42):
        raise ValueError('This OPD protocol uses traditional_opd, four rollouts per question, and base seed 42')
    expected_benchmarks = {'MATH-500': 30} if schedule == 'quick' else {'MATH-500': 500, 'AIME2025': 30}
    if (evaluation['benchmarks'] != expected_benchmarks or evaluation['samples_per_question'] != 1
            or evaluation['before_training'] is not (schedule == 'formal')):
        raise ValueError(f'Evaluation must match the {schedule} benchmark protocol')
    evaluation_tokens = evaluation.get('max_response_tokens', sampling['max_response_tokens'])
    if type(evaluation_tokens) is not int or evaluation_tokens < 1:
        raise ValueError('evaluation.max_response_tokens must be a positive integer')
    if type(config['overlap_metrics']) is not bool:
        raise ValueError('overlap_metrics must be a JSON boolean')
    ids = config['gpu']['ids']
    if not isinstance(ids, list) or not ids or any(type(gpu) is not int for gpu in ids):
        raise ValueError('gpu.ids must be a list of physical GPU indices')
    if type(config['gpu'].get('split_a100_rollout', False)) is not bool:
        raise ValueError('gpu.split_a100_rollout must be a JSON boolean')
    steering = config['steering']
    if method == 'vanilla' and steering != {'alpha': 0}:
        raise ValueError('Vanilla uses an unsteered teacher (alpha=0)')
    if method == 'dynamic':
        required = {'operator', 'alpha', 'teacher_layer', 'sv_max_context_len'}
        if steering.keys() != required:
            raise ValueError('Dynamic steering requires the operator, alpha, layer and capture context')
        reference = config['teacher_reference_sampling']
        if reference.keys() != {'temperature', 'top_p', 'top_k', 'presence_penalty', 'max_response_tokens'}:
            raise ValueError('teacher_reference_sampling requires temperature, top_p, top_k, presence_penalty and max_response_tokens')
        if type(reference['max_response_tokens']) is not int or reference['max_response_tokens'] < 1:
            raise ValueError('teacher_reference_sampling.max_response_tokens must be a positive integer')
    if method == 'static':
        if not {'operator', 'alpha', 'teacher_layer', 'bank'} <= steering.keys():
            raise ValueError('Static steering requires operator, alpha, teacher_layer, and bank')
        if steering['bank'] is not None and not (isinstance(steering['bank'], str) and steering['bank'].strip()):
            raise ValueError('steering.bank must be a non-empty path or null')
        if schedule == 'formal' and steering['bank'] is None:
            if config['gpu'].get('profile') not in DEDICATED_GPU_PROFILES and len(ids) != 2:
                raise ValueError('Automatic static bank preparation requires a dedicated teacher profile or a two-card shared pool')
            if 'preparation' not in steering:
                raise ValueError('Automatic static bank preparation requires steering.preparation')


def training_arguments(config, mode, *, experiment, bank=None):
    training, evaluation, checkpoint, gpu, steering = (
        config[key] for key in ('training', 'evaluation', 'checkpoint', 'gpu', 'steering'))
    method = config['method']
    if method == 'static':
        sampling = config['sampling']
        score_context = sampling['score_context_tokens']
    else:
        sampling = config['student_sampling']
        score_context = config['teacher_scoring']['max_context_tokens']
    flags = {
        'config': experiment, 'run-name': config['run_name'], 'train-output-root': config['train_output_root'],
        'loss': training['loss'], 'learning-rate': training['learning_rate'],
        'batch-size': training['batch_size'], 'total-steps': training['total_steps'],
        'max-response-length': sampling['max_response_tokens'], 'score-max-model-len': score_context,
        'presence-penalty': sampling['presence_penalty'], 'evaluation-freq': evaluation['every'],
        'save-freq': checkpoint['archive_every'], 'checkpoint-retention': checkpoint['retention'],
        'gpu-ids': ','.join(map(str, gpu['ids'])), 'wait-seconds': gpu['wait_seconds'],
        'gpu-profile': gpu.get('profile'), 'student-vllm-runner': gpu.get('student_vllm_runner'),
        'alpha': steering['alpha'], 'operator': steering.get('operator'),
        'teacher-layer': steering.get('teacher_layer'), 'sv-bank': bank,
    }
    evaluation_tokens = evaluation.get('max_response_tokens', sampling['max_response_tokens'])
    if evaluation_tokens != sampling['max_response_tokens']:
        flags['evaluation-max-response-length'] = evaluation_tokens
    if gpu.get('rollout_exclude_ids'):
        flags['student-rollout-exclude-gpus'] = ','.join(map(str, gpu['rollout_exclude_ids']))
    if method == 'dynamic':
        flags['sv-max-context-len'] = steering['sv_max_context_len']
        flags['reference-max-tokens'] = config['teacher_reference_sampling']['max_response_tokens']
    argv = [mode]
    for flag, value in flags.items():
        if value is not None:
            argv.extend((f'--{flag}', str(value)))
    switches = {
        'plan-only': mode == '--check', 'overlap-metrics': config['overlap_metrics'],
        'student-vllm-sync-scheduling': gpu.get('sync_scheduling', False),
        'no-actor-activation-offload': not gpu.get('actor_activation_offload', True),
        'keep-teacher-resident': gpu.get('keep_teacher_resident', False),
        'split-a100-rollout': gpu.get('split_a100_rollout', False),
    }
    argv.extend(f'--{flag}' for flag, enabled in switches.items() if enabled)
    return argv


def hold_launch_lock(path, locks):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = locks.enter_context(path.open('a'))
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise ValueError(f'Another process is launching this run: {path}') from None
    # Keep the lock in the training process after exec replaces this launcher.
    os.set_inheritable(lock.fileno(), True)


def static_preparation(config, mode):
    import run_full_pipeline as pipeline

    steering = config['steering']
    gpu = config['gpu']
    prep = steering['preparation']
    args = [
        '--gpu-ids', ','.join(map(str, gpu['ids'])),
        '--wait-seconds', str(gpu['wait_seconds']),
        '--operator', steering['operator'], '--alpha', str(steering['alpha']),
        '--teacher-layer', str(steering['teacher_layer']),
        '--sv-max-context-len', str(prep['max_context_tokens']),
        '--reference-max-tokens', str(prep['teacher_max_response_tokens']),
        '--source-max-tokens', str(prep['student_max_response_tokens']),
        '--presence-penalty', str(prep['teacher_presence_penalty']),
    ]
    source = prep.get('base_question_source')
    if source is None and mode == '--check':
        source = pipeline.read_json(ROOT / 'configs/ablation.json')['base_question_source']
    if source is not None:
        args.extend(('--base-question-source', source))
    cfg, prep_command = pipeline.preparation(pipeline.parser().parse_args(args))
    if gpu.get('profile') in DEDICATED_GPU_PROFILES:
        prep_command[prep_command.index('--teacher-tp') + 1] = '1'
        prep_command[prep_command.index('--gpu-memory') + 1] = '0.96'
        # TP1 uses a new preparation identity. Existing TP2 results keep their paths.
        prep_command[prep_command.index('--param-name') + 1] += '_teacher_tp1'
        prep_command.extend(('--teacher-gpu-id', str(gpu['ids'][0])))
        cfg = pipeline.build_config(pipeline.ablation_parser().parse_args(prep_command))
    return cfg, prep_command


def static_bank(config, mode, env, locks):
    steering = config['steering']
    experiment = 'configs/ablation.json'
    if steering['bank'] is not None or config['schedule'] == 'quick':
        return experiment, steering['bank']

    # Use the full pipeline's preparation and committed-bank validation for new static runs.
    import run_full_pipeline as pipeline

    cfg, prep_command = static_preparation(config, mode)
    expected_bank = pipeline.component_target(cfg, 'bank_teacher') / 'S-T_global.pt'
    if mode == '--check':
        return experiment, expected_bank

    metadata = ROOT / pipeline.metadata_dir(cfg)
    hold_launch_lock(metadata / 'full_pipeline.lock', locks)
    if not (ROOT / cfg['input_data_dir'] / 'questions_source.json').is_file():
        pipeline.prepare_pool(cfg)
    preview = training_arguments(config, '--check', experiment=experiment, bank=expected_bank)
    subprocess.run([*TRAINER, *preview], env={**env, 'CUDA_VISIBLE_DEVICES': ''},
                   stdout=subprocess.DEVNULL, check=True)
    pipeline.run_command([sys.executable, 'scripts/launch_ablation.py', '--run', *prep_command], env)
    launch_config = metadata / 'launch_config.json'
    saved = pipeline.read_json(launch_config)
    receipt_fields = {'gpu_acceptance_binding', 'gpu_acceptance_receipt'}
    if {k: v for k, v in saved.items() if k not in receipt_fields} != {
            k: v for k, v in cfg.items() if k not in receipt_fields}:
        raise ValueError('Completed preparation config differs from the requested parameters')
    return launch_config, pipeline.committed_bank(cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='Print the effective CPU training plan (default)')
    mode.add_argument('--prepare', action='store_true', help='Freeze the run plan and datasets on CPU')
    mode.add_argument('--run', action='store_true', help='Start or resume training')
    args = parser.parse_args()
    config_path = args.config.resolve()
    try:
        config = json.loads(config_path.read_text())
        validate_config(config)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(f'{args.config}: {exc}')

    os.chdir(ROOT)
    launch_mode = '--run' if args.run else '--prepare' if args.prepare else '--check'
    if not args.run:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    method = config['method']
    if args.prepare and method == 'static' and config['schedule'] == 'formal' and config['steering']['bank'] is None:
        parser.error('Static formal --prepare requires an existing steering.bank path')
    source = prepare(baseline=method == 'vanilla', dynamic_sv=method == 'dynamic',
                     quick=config['schedule'] == 'quick')
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join((str(source), os.environ.get('PYTHONPATH', '')))}
    with ExitStack() as locks:
        experiment, bank = config_path, None
        if args.run or args.prepare:
            from steer_opd.training.paths import training_output_dir
            from steer_opd.training.verl_plan import PAIR

            output = training_output_dir(config, config['run_name'], PAIR)
            hold_launch_lock(output / 'metadata/opd_launch.lock', locks)
        if method == 'static':
            experiment, bank = static_bank(config, launch_mode, env, locks)
        command = [*TRAINER, *training_arguments(config, launch_mode, experiment=experiment, bank=bank)]
        os.execve(sys.executable, command, env)


if __name__ == '__main__':
    main()
