#!/usr/bin/env python3
""
import argparse
from importlib.metadata import version
import json
import os
import sys
from eval_tasks import CODE, EXTRAS, extra_rows, grade, isolated_check
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from rt_core.ckpt_hash import checkpoint_content_id
from rt_core.vec_store import file_sha256
from rt_core.runtime_util import StageCheckpoint, configure_seed, engine_startup_guard
from rt_core.gen_policy import REPETITION_DETECTION, student_sampling, vllm_repetition_detection
from rt_core.task_data import prompt_text
from rt_core.eval_runner import pack_outputs
from rt_core.core_io import ROOT, atomic_json, digest, read_json, require_gpu
from rt_core.model_export import EXPORT_ROOT, model_export
from rt_core.engine.ckpt_retain import MODEL_RECEIPT, validate_model_checkpoint
from rt_core.engine.train_entry import activate_verl
from rt_core.engine.eval_grade import compute_score


SUITES = (
    ('MATH-100', 100, 1, 'accuracy'),
    ('AIME2025', 30, 4, 'avg@4'),
)
EXTRA_SUITES = (
    ('MATH-500', 500, 1, 'accuracy'),
    *((name, count, n, 'accuracy' if n == 1 else f'avg@{n}') for name, (count, n) in EXTRAS.items()),
)


def load_benchmark_rows(selected_names=None):
    selected = set(selected_names or (s[0] for s in SUITES))
    rows = []

    for bname, limit in (('MATH-100', 100), ('MATH-500', 500)):
        if bname in selected:
            math_path = ROOT / 'assets/datasets/MATH-500/test.jsonl'
            math_items = [json.loads(line) for line in math_path.read_text().splitlines() if line.strip()][:limit]
            for i, item in enumerate(math_items):
                rows.append({
                    'benchmark': bname,
                    'data_source': 'eval_ds_m500',
                    'question_id': f'MATH-500/test.jsonl:{i}',
                    'sample_id': f'{bname}/test.jsonl:{i}' if bname == 'MATH-500' else f'MATH-500/test.jsonl:{i}',
                    'sample_index': 0,
                    'question': item['problem'],
                    'ground_truth': str(item['answer']).strip(),
                })

    if 'AIME2025' in selected:
        for part in ('I', 'II'):
            aime_path = ROOT / f'assets/datasets/AIME2025/aime2025-{part}.jsonl'
            aime_items = [json.loads(line) for line in aime_path.read_text().splitlines() if line.strip()]
            for i, item in enumerate(aime_items):
                qid = f'AIME2025/aime2025-{part}.jsonl:{i}'
                for slot in range(4):
                    rows.append({
                        'benchmark': 'AIME2025',
                        'data_source': 'eval_ds_a25',
                        'question_id': qid,
                        'sample_id': f'{qid}/sample-{slot:02d}',
                        'sample_index': slot,
                        'question': item['question'],
                        'ground_truth': str(item['answer']).strip(),
                    })
    rows.extend(extra_rows(selected))
    expected = sum(count * n for name, count, n, _ in (*SUITES, *EXTRA_SUITES) if name in selected)
    if len(rows) != expected or len({r['sample_id'] for r in rows}) != expected:
        raise ValueError('Incomplete or duplicated evaluation requests')
    return rows


def render_prompt(tokenizer, row, *, enable_thinking=False):
    if row.get('messages'):
        return tokenizer.apply_chat_template(row['messages'], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=enable_thinking)
    return prompt_text(tokenizer, row['question'], enable_thinking=enable_thinking)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True,
                        help="")
    parser.add_argument('--step', type=int, default=None)
    parser.add_argument('--initial-thinking', action='store_true',
                        help="")
    parser.add_argument('--checkpoint-dir', type=Path, default=None,
                        help="")
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--presence-penalty', type=float, default=0.0)
    parser.add_argument('--benchmarks', default='MATH-100,AIME2025',
                        help="")
    args = parser.parse_args()
    if args.initial_thinking and (args.step != 0 or args.checkpoint_dir is not None):
        parser.error('--initial-thinking requires --step 0 and the original student')
    if args.checkpoint_dir is None and args.step is None:
        parser.error('--step is required unless --checkpoint-dir is set')
    valid_names = [s[0] for s in (*SUITES, *EXTRA_SUITES)]
    selected_names = tuple(x.strip() for x in args.benchmarks.split(',') if x.strip())
    if not selected_names or any(x not in valid_names for x in selected_names):
        parser.error(f'--benchmarks must be a subset of {valid_names}')

    run = args.run_dir.resolve()
    output = args.output.resolve()
    plan = read_json(run / 'meta/spec.json')
    config = read_json(run / 'meta/engine_cfg.json')
    rollout = config['actor_rollout_ref']['rollout']
    tokenizer_path = ROOT / plan['tokenizer_paths']['student']

    standalone_ckpt = args.checkpoint_dir.resolve() if args.checkpoint_dir is not None else None
    if standalone_ckpt is not None:
        receipt_path = standalone_ckpt / MODEL_RECEIPT
        receipt = read_json(receipt_path)
        expected_binding = digest({k: v for k, v in receipt.items() if k != 'binding'})
        if receipt.get('schema') != 'rt_model_ckpt_v1' or receipt.get('binding') != expected_binding:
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
    rows = load_benchmark_rows(selected_names)
    if args.initial_thinking:
        params_meta['enable_thinking'] = True
    if set(selected_names).intersection(EXTRAS):
        params_meta.update(schema='dapo_extended_v1', rows_sha256=digest(rows),
                           grading_sha256=file_sha256(Path(__file__).with_name('eval_tasks.py')))
    if selected_names != ('MATH-100', 'AIME2025', 'MATH-500'):
        params_meta['benchmarks'] = list(selected_names)
    stage = StageCheckpoint(output, digest(params_meta))
    if stage.load():
        print(json.dumps(read_json(output / 'summary.json'), indent=2), flush=True)
        return

    activate_verl()
    if CODE in selected_names and not isolated_check('assert True'):
        raise RuntimeError('HumanEval sandbox failed its self-test')
    seeds = [plan['seed'] + r['sample_index'] for r in rows]
    raw = output / 'raw' / 'generations.json'
    generated = StageCheckpoint(raw.parent, digest([params_meta, rows, seeds]))
    if generated.load():
        packed = read_json(raw)
    else:
        packed = generate(rows, seeds, tokenizer_path, rollout, sampling, plan, standalone_ckpt,
                          receipt if standalone_ckpt else None, identity, eval_step,
                          enable_thinking=args.initial_thinking)
        atomic_json(raw, packed)
        generated.commit([raw], trajectories=len(packed))

    by_bench = {name: [] for name in selected_names}
    all_responses = []
    for row, res, sd in zip(rows, packed, seeds, strict=True):
        if res['question_id'] != row['sample_id']:
            raise ValueError('Generation does not match the expected question and sample')
        if row['benchmark'] in EXTRAS:
            acc = grade(row, res['text'])
        else:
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
    if args.initial_thinking:
        summary['enable_thinking'] = True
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


def generate(rows, seeds, tokenizer_path, rollout, sampling, plan, standalone_ckpt, receipt, identity, eval_step,
             *, enable_thinking=False):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    prompts = [
        tokenizer.encode(render_prompt(tokenizer, r, enable_thinking=enable_thinking), add_special_tokens=False)
        for r in rows
    ]


    max_required = max(map(len, prompts)) + sampling['max_tokens']
    if max_required > rollout['max_model_len']:
        rollout = {**rollout, 'max_model_len': max_required}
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

    sp_list = [
        SamplingParams(n=1, seed=sd, detokenize=True, repetition_detection=vllm_repetition_detection(), **sampling)
        for sd in seeds
    ]
    outputs = llm.generate([{'prompt_token_ids': p} for p in prompts], sp_list, use_tqdm=True)
    return pack_outputs([{'id': r['sample_id']} for r in rows], prompts, outputs, n=1)


if __name__ == '__main__':
    main()
