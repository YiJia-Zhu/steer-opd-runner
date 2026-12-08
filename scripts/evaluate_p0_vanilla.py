#!/usr/bin/env python3
"""Check and run the deferred P0 Vanilla quick benchmarks with full responses."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.direction_bank import file_sha256
from steer_opd.experiment_runtime import StageCheckpoint, configure_seed, engine_startup_guard
from steer_opd.generation_policy import REPETITION_DETECTION, student_sampling, vllm_repetition_detection
from steer_opd.opd_evaluation import pack_outputs
from steer_opd.resumable_core import ROOT, atomic_json, digest, read_json, require_gpu
from steer_opd.sft_opd_baseline import EXPORT_ROOT, model_export
from steer_opd.training.retention import MODEL_RECEIPT, validate_model_checkpoint
from steer_opd.training.verl_entry import activate_verl
from steer_opd.training.verl_reward import compute_score


SUITES = {'MATH-100': (100, 1, 'accuracy'), 'AIME2025': (30, 4, 'avg@4')}
STEPS = (32, 16, 0)


def frozen_inputs(run, benchmark):
    import pyarrow.parquet as pq

    plan = read_json(run / 'metadata/plan.json')
    if (Path(plan['output']).resolve() != run or plan['baseline_method'] != 'vanilla'
            or not plan.get('p0_training', {}).get('defer_evaluation')):
        raise ValueError('Expected a deferred E0 Vanilla run')
    source = run / 'data/benchmarks.parquet'
    source_hash = file_sha256(source)
    if source_hash != read_json(run / 'metadata/data_manifest.json')['files'][source.name]:
        raise ValueError('The frozen evaluation dataset changed')
    count, samples, _ = SUITES[benchmark]
    rows = pq.read_table(source).to_pylist()
    if benchmark == 'MATH-100':
        rows = [row for row in rows if row['extra_info']['benchmark'] == 'MATH-500'][:count]
        ids = [f'MATH-500/test.jsonl:{i}' for i in range(count)]
    else:
        rows = [row for row in rows if row['extra_info']['benchmark'] == benchmark
                and row['extra_info']['eval_sample_index'] < samples]
        ids = [f'AIME2025/aime2025-{part}.jsonl:{i}' for part in ('I', 'II') for i in range(count // 2)]
    expected = [(qid, sample) for qid in ids for sample in range(samples)]
    actual = [(row['extra_info']['eval_original_question_id'], row['extra_info']['eval_sample_index']) for row in rows]
    if actual != expected or any(not row['reward_model']['ground_truth'] for row in rows):
        raise ValueError(f'Unexpected question or sample coverage for {benchmark}')
    return plan, rows, source_hash


def model_identity(run, plan, step):
    if step == 0:
        return {'initial_model_content_id': plan['assets']['model_content_ids']['student']}
    checkpoint = run / 'checkpoints' / f'global_step_{step}'
    receipt_path = checkpoint / MODEL_RECEIPT
    receipt = read_json(receipt_path)
    if receipt['step'] != step or receipt['plan_binding'] != plan['binding']:
        raise ValueError(f'Checkpoint receipt differs from the E0 plan at step {step}')
    return {'checkpoint': str(checkpoint), 'model_receipt_sha256': file_sha256(receipt_path)}


def responses_for(rows, prompts, settings, model, tokenizer_path, rollout):
    from vllm import LLM, SamplingParams

    configure_seed(settings['seed'])
    require_gpu()
    os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    engine_options = ('dtype', 'enforce_eager', 'max_model_len', 'max_num_seqs',
                      'max_num_batched_tokens', 'enable_chunked_prefill', 'enable_prefix_caching',
                      'gpu_memory_utilization')
    with engine_startup_guard(1200):
        llm = LLM(model=str(model), tokenizer=str(tokenizer_path), tensor_parallel_size=1,
                  generation_config='vllm', seed=settings['seed'],
                  worker_extension_cls='verl.workers.rollout.vllm_rollout.utils.vLLMColocateWorkerExtension',
                  **{key: rollout[key] for key in engine_options}, **rollout['engine_kwargs']['vllm'])
    tokenizer = llm.get_tokenizer()
    added_vocab = tokenizer.get_added_vocab()
    banned_tokens = [added_vocab[token] for token in ('<|image_pad|>', '<|video_pad|>') if token in added_vocab]
    llm.collective_rpc('monkey_patch_model', kwargs={'vocab_size': len(tokenizer), 'banned_token_ids': banned_tokens})
    sampling = settings['sampling']
    params = [SamplingParams(n=1, seed=seed, detokenize=True,
                            repetition_detection=vllm_repetition_detection(), **sampling)
              for seed in settings['trajectory_seeds']]
    outputs = llm.generate([{'prompt_token_ids': tokens} for tokens in prompts], params, use_tqdm=True)
    questions = [{'id': row['extra_info']['question_id']} for row in rows]
    packed = pack_outputs(questions, prompts, outputs, n=1)
    results = []
    for row, result, seed in zip(rows, packed, settings['trajectory_seeds'], strict=True):
        info = row['extra_info']
        if not result['finish_reason'] or not result['token_ids']:
            raise ValueError(f'Missing finished trajectory for {result["question_id"]}')
        results.append({**result, 'sample_id': result['question_id'], 'seed': seed,
                        'question_id': info['eval_original_question_id'], 'question': info['question'],
                        'sample_index': info['eval_sample_index']})
    return results


def evaluate(run, output, benchmark, step, *, check=False, presence_penalty=None):
    from transformers import AutoTokenizer

    plan, rows, benchmark_hash = frozen_inputs(run, benchmark)
    identity = model_identity(run, plan, step)
    config_path = run / 'metadata/verl_config.json'
    config = read_json(config_path)
    rollout = config['actor_rollout_ref']['rollout']
    settings = plan['settings']
    tokenizer_path = ROOT / plan['tokenizer_paths']['student']
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    template_kwargs = config['data']['apply_chat_template_kwargs']
    prompts = [tokenizer.apply_chat_template(row['prompt'], tokenize=True, return_dict=False,
               add_generation_prompt=True, **template_kwargs) for row in rows]
    count, samples, metric = SUITES[benchmark]
    max_prompt = max(map(len, prompts))
    max_new = settings['evaluation_max_response_length']
    if max_prompt > config['data']['max_prompt_length'] or max_prompt + max_new > rollout['max_model_len']:
        raise ValueError('A benchmark prompt exceeds the configured context limit')
    sampling_settings = settings if presence_penalty is None else {**settings, 'presence_penalty': presence_penalty}
    parameters = {
        'benchmark': benchmark, 'step': step, 'training_plan_binding': plan['binding'], 'model': identity,
        'benchmark_parquet_sha256': benchmark_hash, 'verl_config_sha256': file_sha256(config_path),
        'questions': count, 'samples_per_question': samples, 'trajectories': len(rows), 'metric': metric,
        'seed': plan['seed'], 'template_kwargs': template_kwargs, 'steering': False, 'vllm': version('vllm'),
        'sampling': {**student_sampling(sampling_settings), 'max_tokens': max_new,
                     'repetition_penalty': rollout['repetition_penalty'], 'ignore_eos': rollout['ignore_eos']},
        'repetition_detection': REPETITION_DETECTION,
        'trajectory_seeds': [plan['seed'] + row['extra_info']['eval_sample_index'] for row in rows],
        'max_prompt_tokens': max_prompt, 'responses': 'responses.json',
        'response_fields': ['text', 'token_ids', 'prompt_token_ids', 'finish_reason', 'stop_reason'],
    }
    print(json.dumps({**parameters, 'trajectory_seeds': sorted(set(parameters['trajectory_seeds']))}), flush=True)
    if check:
        return

    stage = StageCheckpoint(output / benchmark / f'step_{step}', digest(parameters))
    response_path = stage.output / 'responses.json'
    params_path = stage.output / 'parameters.json'
    metrics_path = stage.output / 'metrics.json'
    if stage.load():
        return read_json(metrics_path)
    atomic_json(params_path, parameters)
    activate_verl()
    if response_path.is_file():
        responses = read_json(response_path)
    else:
        model = ROOT / plan['student']
        if step:
            checkpoint = Path(identity['checkpoint'])
            receipt = validate_model_checkpoint(checkpoint, plan)
            identity_for_export = {**identity, 'verl_revision': plan['verl_revision'], 'format': 'p0_hf_bfloat16'}
            target = EXPORT_ROOT / digest(identity_for_export)
            model_export(checkpoint / 'actor', target, identity_for_export,
                         sum(entry['bytes'] for entry in receipt['files'].values()), materialize=True)
            model = target / 'model'
        elif checkpoint_content_id(model) != identity['initial_model_content_id']:
            raise ValueError('The initial student weights changed')
        responses = responses_for(rows, prompts, parameters, model, tokenizer_path, rollout)
        atomic_json(response_path, responses)
    correct = 0
    for row, answer in zip(rows, responses, strict=True):
        if answer['sample_id'] != row['extra_info']['question_id']:
            raise ValueError('Saved responses do not cover the expected sample IDs')
        correct += compute_score(row['data_source'], answer['text'], row['reward_model']['ground_truth'])['acc']
    metrics = {'step': step, 'benchmark': benchmark, 'questions': count, 'samples_per_question': samples,
               'trajectories': len(responses), 'correct_trajectories': int(correct), metric: correct / len(responses),
               'length_stops': sum(answer['finish_reason'] == 'length' for answer in responses),
               'responses': str(response_path)}
    atomic_json(metrics_path, metrics)
    stage.commit([params_path, response_path, metrics_path], trajectories=len(responses))
    print(json.dumps(metrics), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--step', type=int, choices=STEPS)
    parser.add_argument('--benchmark', choices=SUITES)
    parser.add_argument('--presence-penalty', type=float)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    run, output = args.run_dir.resolve(), args.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs/step_5_eval'):
        parser.error('--output must be inside outputs/step_5_eval')
    if args.benchmark and args.step is not None:
        evaluate(run, output, args.benchmark, args.step, check=args.check, presence_penalty=args.presence_penalty)
        return
    results = []
    for benchmark in (args.benchmark,) if args.benchmark else SUITES:
        for step in (args.step,) if args.step is not None else STEPS:
            if args.check:
                evaluate(run, output, benchmark, step, check=True, presence_penalty=args.presence_penalty)
            else:
                # A separate process releases vLLM GPU memory before the next checkpoint.
                command = [sys.executable, __file__, '--run-dir', str(run), '--output', str(output),
                           '--benchmark', benchmark, '--step', str(step)]
                if args.presence_penalty is not None:
                    command.extend(['--presence-penalty', str(args.presence_penalty)])
                subprocess.run(command, cwd=ROOT, check=True)
                results.append(read_json(output / benchmark / f'step_{step}' / 'metrics.json'))
    if results and args.step is None and not args.benchmark:
        atomic_json(output / 'summary.json', results)


if __name__ == '__main__':
    main()
