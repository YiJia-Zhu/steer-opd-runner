#!/usr/bin/env python3
"""Evaluate steered frozen teacher (Qwen3.5-35B-A3B) standalone accuracy & length on MATH-100.

Tests directly whether injecting dynamic SV (L35 Prefix-512 vs L33 GDN negative control)
preserves or degrades the teacher's own mathematical reasoning accuracy, and how it shifts
response length / stopping behavior.
"""
import json
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import torch

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.easysteer_plugin import ALGORITHM
from steer_opd.easysteer_static import require_easysteer
from steer_opd.experiment_runtime import StageCheckpoint, configure_seed
from steer_opd.generation_policy import student_sampling, vllm_repetition_detection
from steer_opd.math_data import prompt_ids
from steer_opd.p0_reference import CONTEXT, TEACHER, TOKENIZER
from steer_opd.p0_s0_v2 import OUTPUT as S0_V2_OUTPUT
from steer_opd.p0_screen import committed_file, load_codec
from steer_opd.resumable_core import ROOT, atomic_json, digest
from steer_opd.training.p0_protocol import SEED
from steer_opd.training.sleep_engine import create_sleep_engine


MAX_NEW_TOKENS = 16384
OUT_ROOT = ROOT / 'outputs/step_5_eval/steered_teacher_math100'


def load_math100():
    path = ROOT / 'assets/datasets/MATH-500/test.jsonl'
    items = [json.loads(line) for line in path.read_text().splitlines() if line.strip()][:100]
    return [
        {'id': f'MATH-500/test.jsonl:{i}', 'question': item['problem'], 'gold': str(item['answer']).strip()}
        for i, item in enumerate(items)
    ]


def build_gen_spec(name, vectors, alpha):
    if not vectors or alpha == 0.0:
        return False
    require_easysteer()
    from vllm.model_hooks.steering.api import ApplySpec, SteeringSpec, VectorSpec
    from vllm.model_hooks.steering.payloads import DirectionVector
    return SteeringSpec(vectors=[VectorSpec(
        data=DirectionVector(vectors),
        layers=list(vectors),
        algorithm=ALGORITHM,
        scale=float(alpha),
        normalize=False,
        apply=ApplySpec(prompt_positions=[-1], generation='all'),
        name=f'teacher-math100-{name}',
    )])


def grade_with_opd_venv(responses_path):
    """Grade saved responses with the exact pinned verl math_verify grader in .venv-opd."""
    grader_code = """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path('src').resolve()))
from steer_opd.training.verl_entry import activate_verl
activate_verl()
from steer_opd.training.p0_protocol import graded_correct
rows = json.loads(Path(sys.argv[1]).read_text())
for r in rows:
    r['correct'] = bool(graded_correct(r['text'], r['gold']))
Path(sys.argv[1]).write_text(json.dumps(rows, ensure_ascii=False, indent=2))
print(sum(r['correct'] for r in rows))
"""
    out = subprocess.check_output(
        [str(ROOT / '.venv-opd/bin/python'), '-c', grader_code, str(responses_path)],
        cwd=ROOT, text=True,
    )
    return int(out.strip().splitlines()[-1])


def main():
    configure_seed(SEED)
    questions = load_math100()
    codec = load_codec(TOKENIZER)
    teacher_id = checkpoint_content_id(ROOT / TEACHER)

    # Load pre-cached probe64 Prefix-512 & Full-Body directions (identical to V3 offline & training)
    pool_path = committed_file(ROOT / S0_V2_OUTPUT / 'pools' / 'v3_late_and_prefix512', 'pools.pt')
    pdata = torch.load(pool_path, map_location='cpu', weights_only=True)
    qids = pdata['qids']
    pref_dirs, full_dirs = {}, {}
    for l in (33, 35):
        dp = torch.stack([pdata['pref_s'][l][q] - pdata['pref_t'][l][q] for q in qids]).mean(0)
        df = torch.stack([pdata['full_s'][l][q] - pdata['full_t'][l][q] for q in qids]).mean(0)
        pref_dirs[l] = dp / dp.norm()
        full_dirs[l] = df / df.norm()

    conditions = [
        ('teacher_vanilla', {}, 0.0),
        ('l35_pref512_slerp_0.03', {35: pref_dirs[35]}, 0.03),
        ('l35_pref512_slerp_0.05', {35: pref_dirs[35]}, 0.05),
        ('l35_pref512_slerp_0.10', {35: pref_dirs[35]}, 0.10),
        ('l33_full_slerp_0.05', {33: full_dirs[33]}, 0.05),
    ]

    prompts = [{'prompt_token_ids': prompt_ids(codec.tokenizer, q['question'], enable_thinking=False)} for q in questions]
    allowed = codec.valid_ids if len(codec.valid_ids) != codec.support_size else None

    stages = {}
    for name, vecs, alpha in conditions:
        key = digest({
            'schema': 'steered_teacher_math100_v1',
            'cond': name, 'alpha': alpha, 'layers': sorted(vecs),
            'teacher': teacher_id, 'seed': SEED, 'max_new_tokens': MAX_NEW_TOKENS,
        })
        stages[name] = StageCheckpoint(OUT_ROOT / name, key)

    pending = [c for c in conditions if not stages[c[0]].load()]
    if pending:
        from vllm import SamplingParams
        engine = create_sleep_engine(
            ROOT / TEACHER, codec.support_size, max_model_len=CONTEXT,
            tensor_parallel_size=1, memory=0.90, enforce_eager=True, disable_autotune=True,
        )
        for idx, (name, vecs, alpha) in enumerate(pending, 1):
            t0 = time.monotonic()
            spec = build_gen_spec(name, vecs, alpha)
            params = SamplingParams(
                **student_sampling({'presence_penalty': 0.0}),
                n=1, seed=SEED, max_tokens=MAX_NEW_TOKENS,
                stop_token_ids=sorted(codec.eos),
                allowed_token_ids=allowed,
                repetition_detection=vllm_repetition_detection(),
            )
            outputs = engine.generate(prompts, params, steering=[spec] * len(prompts), use_tqdm=True)
            elapsed = time.monotonic() - t0
            rows = []
            for q, out in zip(questions, outputs, strict=True):
                res = out.outputs[0]
                rows.append({
                    'id': q['id'], 'question': q['question'], 'gold': q['gold'],
                    'text': res.text, 'token_count': len(res.token_ids),
                    'finish_reason': res.finish_reason, 'stop_reason': res.stop_reason,
                })
            resp_path = stages[name].output / 'responses.json'
            atomic_json(resp_path, rows)
            correct = grade_with_opd_venv(resp_path)
            rows = json.loads(resp_path.read_text())
            lens = sorted(r['token_count'] for r in rows)
            stops = sum(r['finish_reason'] == 'stop' and r.get('stop_reason') != 'repetition_detected' for r in rows)
            len_stops = sum(r['finish_reason'] == 'length' for r in rows)
            rep_stops = sum(r.get('stop_reason') == 'repetition_detected' for r in rows)
            summary = {
                'condition': name,
                'layers': sorted(vecs),
                'alpha': alpha,
                'questions': len(rows),
                'correct': correct,
                'accuracy': correct / len(rows),
                'mean_tokens': sum(lens) / len(lens),
                'median_tokens': 0.5 * (lens[49] + lens[50]),
                'normal_stops': stops,
                'length_stops': len_stops,
                'repetition_stops': rep_stops,
                'seconds': elapsed,
                'wrong_ids': [r['id'] for r in rows if not r['correct']],
            }
            sum_path = stages[name].output / 'summary.json'
            atomic_json(sum_path, summary)
            stages[name].commit([resp_path, sum_path], accuracy=summary['accuracy'])
            print(
                f"[{idx}/{len(pending)}] {name:24s} | acc={summary['accuracy']*100:5.1f}% ({correct}/100) "
                f"| mean_tok={summary['mean_tokens']:6.1f} | med={summary['median_tokens']:6.1f} "
                f"| stop/len/rep={stops}/{len_stops}/{rep_stops} | {elapsed:.1f}s",
                flush=True,
            )

    # Print unified comparison table
    all_summaries = [json.loads((stages[name].output / 'summary.json').read_text()) for name, _, _ in conditions]
    atomic_json(OUT_ROOT / 'all_summaries.json', all_summaries)
    print('\n=== Steered Teacher Standalone MATH-100 Summary ===')
    hdr = f"{'Condition':26s} | {'MATH-100':10s} | {'MeanTok':8s} | {'MedTok':7s} | {'stop/len/rep':12s}"
    print(hdr); print('-' * len(hdr))
    for s in all_summaries:
        print(
            f"{s['condition']:26s} | {s['accuracy']*100:5.1f}% ({s['correct']:2d}) "
            f"| {s['mean_tokens']:8.1f} | {s['median_tokens']:7.1f} "
            f"| {s['normal_stops']:3d}/{s['length_stops']:2d}/{s['repetition_stops']:2d}"
        )


if __name__ == '__main__':
    main()
