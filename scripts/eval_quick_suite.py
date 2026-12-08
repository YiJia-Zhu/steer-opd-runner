#!/usr/bin/env python3
"""Evaluate any OPD checkpoint (or initial student) on MATH-100 (100x1) + AIME2025 avg@4 (30x4) in one vLLM load."""
import argparse
from importlib.metadata import version
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.direction_bank import file_sha256
from steer_opd.experiment_runtime import StageCheckpoint, configure_seed, engine_startup_guard
from steer_opd.generation_policy import REPETITION_DETECTION, student_sampling, vllm_repetition_detection
from steer_opd.math_data import prompt_text
from steer_opd.opd_evaluation import pack_outputs
from steer_opd.resumable_core import ROOT, atomic_json, digest, read_json, require_gpu
from steer_opd.sft_opd_baseline import EXPORT_ROOT, model_export
from steer_opd.training.retention import MODEL_RECEIPT, validate_model_checkpoint
from steer_opd.training.verl_entry import activate_verl
from steer_opd.training.verl_reward import compute_score


SUITES = (
    ('MATH-100', 100, 1, 'accuracy'),
    ('AIME2025', 30, 4, 'avg@4'),
)
EXTRA_SUITES = (
    ('MATH-500', 500, 1, 'accuracy'),
)


def load_benchmark_rows(selected_names=None):
    selected = set(selected_names or (s[0] for s in SUITES))
    rows = []
    # 1. MATH-100 (first 100 of MATH-500/test.jsonl) or full MATH-500
    for bname, limit in (('MATH-100', 100), ('MATH-500', 500)):
        if bname in selected:
            math_path = ROOT / 'assets/datasets/MATH-500/test.jsonl'
            math_items = [json.loads(line) for line in math_path.read_text().splitlines() if line.strip()][:limit]
            for i, item in enumerate(math_items):
                rows.append({
                    'benchmark': bname,
                    'data_source': 'steer_eval_MATH-500',
                    'question_id': f'MATH-500/test.jsonl:{i}',
                    'sample_id': f'{bname}/test.jsonl:{i}' if bname == 'MATH-500' else f'MATH-500/test.jsonl:{i}',
                    'sample_index': 0,
                    'question': item['problem'],
                    'ground_truth': str(item['answer']).strip(),
                })
    # 2. AIME2025 avg@4 (15 I + 15 II, 4 samples each)
    if 'AIME2025' in selected:
        for part in ('I', 'II'):
            aime_path = ROOT / f'assets/datasets/AIME2025/aime2025-{part}.jsonl'
            aime_items = [json.loads(line) for line in aime_path.read_text().splitlines() if line.strip()]
            for i, item in enumerate(aime_items):
                qid = f'AIME2025/aime2025-{part}.jsonl:{i}'
                for slot in range(4):
                    rows.append({
                        'benchmark': 'AIME2025',
                        'data_source': 'steer_eval_AIME2025',
                        'question_id': qid,
                        'sample_id': f'{qid}/sample-{slot:02d}',
                        'sample_index': slot,
                        'question': item['question'],
                        'ground_truth': str(item['answer']).strip(),
                    })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True,
                        help='Run directory (or reference run directory for engine config when --checkpoint-dir is set)')
    parser.add_argument('--step', type=int, default=None)
    parser.add_argument('--checkpoint-dir', type=Path, default=None,
                        help='Optional standalone checkpoint folder (e.g. copied remote global_step_32)')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--presence-penalty', type=float, default=0.0)
    parser.add_argument('--benchmarks', default='MATH-100,AIME2025',
                        help='Comma-separated subset of MATH-100,AIME2025 (e.g. MATH-100 for fast screening)')
    args = parser.parse_args()
    if args.checkpoint_dir is None and args.step is None:
        parser.error('--step is required unless --checkpoint-dir is set')
    valid_names = [s[0] for s in (*SUITES, *EXTRA_SUITES)]
    selected_names = tuple(x.strip() for x in args.benchmarks.split(',') if x.strip())
    if not selected_names or any(x not in valid_names for x in selected_names):
        parser.error(f'--benchmarks must be a subset of {valid_names}')

    run = args.run_dir.resolve()
    output = args.output.resolve()
    plan = read_json(run / 'metadata/plan.json')
    config = read_json(run / 'metadata/verl_config.json')
    rollout = config['actor_rollout_ref']['rollout']
    tokenizer_path = ROOT / plan['tokenizer_paths']['student']

    standalone_ckpt = args.checkpoint_dir.resolve() if args.checkpoint_dir is not None else None
    if standalone_ckpt is not None:
        receipt_path = standalone_ckpt / MODEL_RECEIPT
        receipt = read_json(receipt_path)
        expected_binding = digest({k: v for k, v in receipt.items() if k != 'binding'})
        if receipt.get('schema') != 'opd_model_checkpoint_v1' or receipt.get('binding') != expected_binding:
            raise ValueError('Standalone model checkpoint receipt identity is invalid')
        if args.step is not None and args.step != receipt['step']:
            raise ValueError(f"--step {args.step} does not match standalone checkpoint step {receipt['step']}")
        eval_step = int(receipt['step'])
        identity = {
            'checkpoint': str(standalone_ckpt),
            'plan_binding': receipt['plan_binding'],
            'model_receipt_sha256': file_sha256(receipt_path),
        }
    elif args.step == 0:
        eval_step = 0
        identity = {'initial_model_content_id': plan['assets']['model_content_ids']['student']}
    else:
        eval_step = args.step
        ckpt = run / 'checkpoints' / f'global_step_{args.step}'
        receipt_path = ckpt / MODEL_RECEIPT
        receipt = read_json(receipt_path)
        identity = {'checkpoint': str(ckpt), 'model_receipt_sha256': file_sha256(receipt_path)}

    sampling = {
        **student_sampling({'presence_penalty': args.presence_penalty}),
        'max_tokens': 16384,
        'repetition_penalty': rollout.get('repetition_penalty', 1.0),
        'ignore_eos': rollout.get('ignore_eos', False),
    }
    params_meta = {
        'schema': 'quick_suite_math100_aime4_v1',
        'run_dir': str(standalone_ckpt if standalone_ckpt is not None else run),
        'step': eval_step,
        'model': identity,
        'seed': plan['seed'],
        'vllm': version('vllm'),
        'sampling': sampling,
        'repetition_detection': REPETITION_DETECTION,
    }
    if selected_names != tuple(valid_names):
        params_meta['benchmarks'] = list(selected_names)
    stage = StageCheckpoint(output, digest(params_meta))
    if stage.load():
        print(json.dumps(read_json(output / 'summary.json'), indent=2), flush=True)
        return

    rows = load_benchmark_rows(selected_names)
    activate_verl()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    prompts = [
        tokenizer.encode(prompt_text(tokenizer, r['question'], enable_thinking=False), add_special_tokens=False)
        for r in rows
    ]

    model_path = ROOT / plan['student']
    if standalone_ckpt is not None:
        for rel_name, meta in receipt['files'].items():
            fpath = standalone_ckpt / rel_name
            if not fpath.is_file() or fpath.stat().st_size != meta['bytes'] or file_sha256(fpath) != meta['sha256']:
                raise ValueError(f'Standalone checkpoint file mismatch: {rel_name}')
        export_id = {**identity, 'verl_revision': plan['verl_revision'], 'format': 'p0_hf_bfloat16'}
        target = EXPORT_ROOT / digest(export_id)
        model_export(
            standalone_ckpt / 'actor',
            target,
            export_id,
            sum(entry['bytes'] for entry in receipt['files'].values()),
            materialize=True,
        )
        model_path = target / 'model'
    elif eval_step > 0:
        ckpt = Path(identity['checkpoint'])
        receipt = validate_model_checkpoint(ckpt, plan)
        export_id = {**identity, 'verl_revision': plan['verl_revision'], 'format': 'p0_hf_bfloat16'}
        target = EXPORT_ROOT / digest(export_id)
        model_export(
            ckpt / 'actor',
            target,
            export_id,
            sum(entry['bytes'] for entry in receipt['files'].values()),
            materialize=True,
        )
        model_path = target / 'model'
    elif checkpoint_content_id(model_path) != identity['initial_model_content_id']:
        raise ValueError('Initial student weights changed')

    configure_seed(plan['seed'])
    require_gpu()
    os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    engine_options = (
        'dtype', 'enforce_eager', 'max_model_len', 'max_num_seqs',
        'max_num_batched_tokens', 'enable_chunked_prefill', 'enable_prefix_caching',
        'gpu_memory_utilization',
    )
    with engine_startup_guard(1200):
        llm = LLM(
            model=str(model_path),
            tokenizer=str(tokenizer_path),
            tensor_parallel_size=1,
            generation_config='vllm',
            seed=plan['seed'],
            worker_extension_cls='verl.workers.rollout.vllm_rollout.utils.vLLMColocateWorkerExtension',
            **{k: rollout[k] for k in engine_options if k in rollout},
            **rollout['engine_kwargs']['vllm'],
        )
    tok = llm.get_tokenizer()
    added = tok.get_added_vocab()
    banned = [added[t] for t in ('<|image_pad|>', '<|video_pad|>') if t in added]
    llm.collective_rpc('monkey_patch_model', kwargs={'vocab_size': len(tok), 'banned_token_ids': banned})

    seeds = [plan['seed'] + r['sample_index'] for r in rows]
    sp_list = [
        SamplingParams(n=1, seed=sd, detokenize=True, repetition_detection=vllm_repetition_detection(), **sampling)
        for sd in seeds
    ]
    outputs = llm.generate([{'prompt_token_ids': p} for p in prompts], sp_list, use_tqdm=True)
    packed = pack_outputs([{'id': r['sample_id']} for r in rows], prompts, outputs, n=1)

    by_bench = {'MATH-100': [], 'AIME2025': [], 'MATH-500': []}
    all_responses = []
    for row, res, sd in zip(rows, packed, seeds, strict=True):
        acc = int(compute_score(row['data_source'], res['text'], row['ground_truth'])['acc'])
        rec = {
            **res,
            'benchmark': row['benchmark'],
            'question_id': row['question_id'],
            'sample_id': row['sample_id'],
            'sample_index': row['sample_index'],
            'seed': sd,
            'correct': bool(acc),
            'token_count': len(res['token_ids']),
        }
        all_responses.append(rec)
        by_bench[row['benchmark']].append(rec)

    summary = {
        'run_dir': str(standalone_ckpt if standalone_ckpt is not None else run),
        'step': eval_step,
        'presence_penalty': args.presence_penalty,
        'benchmarks': {},
    }
    for bname, count, samples, metric in (*SUITES, *EXTRA_SUITES):
        if bname not in selected_names:
            continue
        items = by_bench[bname]
        lens = sorted(x['token_count'] for x in items)
        n = len(items)
        med = lens[n // 2] if n % 2 else 0.5 * (lens[n // 2 - 1] + lens[n // 2])
        correct = sum(x['correct'] for x in items)
        stops = sum(x['finish_reason'] == 'stop' and x.get('stop_reason') != 'repetition_detected' for x in items)
        length_stops = sum(x['finish_reason'] == 'length' for x in items)
        rep_stops = sum(x.get('stop_reason') == 'repetition_detected' for x in items)
        summary['benchmarks'][bname] = {
            'questions': count,
            'samples_per_question': samples,
            'trajectories': n,
            'correct_trajectories': correct,
            metric: correct / n,
            'mean_tokens': sum(lens) / n,
            'median_tokens': med,
            'normal_stops': stops,
            'length_stops': length_stops,
            'repetition_stops': rep_stops,
        }

    resp_path = output / 'responses.json'
    sum_path = output / 'summary.json'
    atomic_json(resp_path, all_responses)
    atomic_json(sum_path, summary)
    stage.commit([resp_path, sum_path], trajectories=len(all_responses))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
