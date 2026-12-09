#!/usr/bin/env python3
"""Build pure-DAPO 64-question clean probe set (`dapo_probe64`) and frozen teacher pools
(`V4-1b Prefix-512` 1D pools + `V5-7 Equal-Depth` 2D token_states) strictly from `dapo_probe_n1024_v1`."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from steer_opd.easysteer_extraction import capture_budgets
from steer_opd.experiment_runtime import configure_seed, engine_startup_guard
from steer_opd.extraction import encode_answer
from steer_opd.generation_policy import student_sampling, vllm_repetition_detection
from steer_opd.math_data import prompt_ids, prompt_text
from steer_opd.p0_reference import CONTEXT, MAX_NEW_TOKENS, TEACHER, TOKENIZER
from steer_opd.p0_screen import STUDENT, load_codec
from steer_opd.resumable_core import atomic_json, atomic_torch, read_json
from steer_opd.training.p0_protocol import SEED, graded_correct, rollout_health
from steer_opd.training.verl_entry import activate_verl

PROBE_SIZE = 64
BATCH_CANDIDATES = 128
PREF512_LAYERS = [19, 23, 27, 31, 33, 35, 36, 37, 38, 39]
TOKEN_STATE_LAYERS = [31, 35]
MAX_T_RESP = 8192


def sample_student_until_64(candidates: list[dict], out_dir: Path) -> list[dict]:
    """Sample Step-0 Qwen3-4B (16K, seed=42) in batches of 128 on teacher-passing Probe-1024 items
    until at least 64 both-correct & normal-EOS pairs are obtained in canonical ID order."""
    probe_file = out_dir / 'probe64' / 'probe_set.json'
    if probe_file.is_file():
        saved = read_json(probe_file)
        if len(saved.get('items', ())) == PROBE_SIZE:
            print(f'Reusing existing {probe_file} ({PROBE_SIZE} items)', flush=True)
            return saved['items']

    activate_verl()
    # Fail-fast grader smoke test BEFORE spinning up vLLM!
    assert graded_correct(r'\boxed{42}', '42') is True
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    s_codec = load_codec(STUDENT)
    s_tok = AutoTokenizer.from_pretrained(ROOT / STUDENT, local_files_only=True)
    os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    with engine_startup_guard(1200):
        llm = LLM(
            model=str(ROOT / STUDENT),
            tokenizer=str(ROOT / STUDENT),
            dtype='bfloat16',
            max_model_len=1024 + MAX_NEW_TOKENS,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.85,
            enable_prefix_caching=False,
            generation_config='vllm',
            seed=SEED,
        )
    params = SamplingParams(
        **student_sampling(),
        n=1,
        seed=SEED,
        max_tokens=MAX_NEW_TOKENS,
        stop_token_ids=sorted(s_codec.eos),
        repetition_detection=vllm_repetition_detection(),
    )
    selected = []
    sampled_total = 0
    for start in range(0, len(candidates), BATCH_CANDIDATES):
        if len(selected) >= PROBE_SIZE:
            break
        chunk = candidates[start : start + BATCH_CANDIDATES]
        prompts = [{'prompt_token_ids': prompt_ids(s_tok, c['question'], enable_thinking=False)} for c in chunk]
        outputs = llm.generate(prompts, params, use_tqdm=True)
        sampled_total += len(outputs)
        for cand, out in zip(chunk, outputs, strict=True):
            res = out.outputs[0]
            toks = list(res.token_ids)
            sampled_stop = toks[-1] if toks and res.finish_reason == 'stop' else None
            health = rollout_health(toks, s_codec.eos, sampled_stop_id=sampled_stop, stop_reason=res.stop_reason)
            if health['normal_eos'] and graded_correct(res.text, cand['gold']):
                selected.append({
                    'id': cand['id'],
                    'question': cand['question'],
                    'gold': cand['gold'],
                    'student_text': res.text,
                    'student_tokens': len(toks),
                    'teacher_text': cand['teacher_text'],
                    'teacher_tokens': cand['teacher_tokens'],
                })
                if len(selected) == PROBE_SIZE:
                    break
        print(f'DAPO probe64 search: sampled={sampled_total}, qualifying_both_correct={len(selected)}', flush=True)

    if len(selected) < PROBE_SIZE:
        raise RuntimeError(f'Only {len(selected)} qualifying both-correct probes found in {len(candidates)} candidates')

    payload = {
        'schema': 'dapo_clean_probe64_v1',
        'source_pool': 'data/opd/dapo_probe_n1024_v1',
        'seed': SEED,
        'sampled_candidates': sampled_total,
        'count': len(selected),
        'mean_student_tokens': round(sum(x['student_tokens'] for x in selected) / len(selected), 2),
        'mean_teacher_tokens': round(sum(x['teacher_tokens'] for x in selected) / len(selected), 2),
        'items': selected,
    }
    atomic_json(probe_file, payload)
    print(f'Saved {len(selected)} pure-DAPO probe64 items to {probe_file}', flush=True)
    return selected


def build_teacher_pools(probe_items: list[dict], out_dir: Path) -> None:
    from steer_opd.training.sleep_engine import create_sleep_engine

    pref_path = out_dir / 'pools' / 'v4_1b_pref512_teacher' / 'pools.pt'
    tok_path = out_dir / 'pools' / 'v5_7_eqdepth_openclose_teacher' / 'token_states.pt'
    if pref_path.is_file() and tok_path.is_file():
        print(f'Reusing existing {pref_path} and {tok_path}', flush=True)
        return

    t_codec = load_codec(TOKENIZER)
    hidden_size = read_json(ROOT / TEACHER / 'config.json')['text_config']['hidden_size']
    engine = create_sleep_engine(
        ROOT / TEACHER,
        t_codec.support_size,
        max_model_len=CONTEXT,
        tensor_parallel_size=1,
        memory=0.88,
        multi_vector=False,
        enforce_eager=True,
        disable_autotune=True,
    )
    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    scheduler = engine.llm_engine.vllm_config.scheduler_config
    pref_by_qid: dict[str, dict[int, torch.Tensor]] = {}
    tok_by_qid: dict[str, dict[int, torch.Tensor]] = {}

    for start in range(0, len(probe_items), 32):
        chunk = probe_items[start : start + 32]
        work = []
        for it in chunk:
            p = prompt_text(t_codec.tokenizer, it['question'], enable_thinking=False)
            enc = encode_answer(t_codec.tokenizer, p, it['teacher_text'], CONTEXT - 1)
            p_len = len(enc['prompt_ids'])
            r_len = min(len(enc['response_ids']), MAX_T_RESP)
            if r_len < 1:
                raise ValueError(f'Empty teacher response tokens for {it["id"]}')
            tokens = enc['input_ids'][: p_len + r_len]
            positions = list(range(p_len, p_len + r_len))
            work.append((it['id'], tokens, positions, min(512, r_len)))

        budgets = capture_budgets(
            sum(len(pos) for _, _, pos, _ in work), hidden_size, len(PREF512_LAYERS), scheduler.max_num_batched_tokens
        )
        res = capture(
            engine,
            [{'prompt_token_ids': tok} for _, tok, _, _ in work],
            max_tokens=1,
            layers=PREF512_LAYERS,
            dtype='bfloat16',
            steering=False,
            seed=SEED,
            repetition_detection=vllm_repetition_detection(),
            per_prompt_selects=[SelectSpec(prompt_positions=pos) for _, _, pos, _ in work],
            **budgets,
        )
        for idx, (qid, _, _, pref_len) in enumerate(work):
            sample = res.sample(idx)
            pref_by_qid[qid] = {
                l: sample[l][:pref_len].detach().cpu().float().mean(0)
                for l in PREF512_LAYERS
            }
            tok_by_qid[qid] = {
                l: sample[l].detach().cpu().to(torch.bfloat16).contiguous()
                for l in TOKEN_STATE_LAYERS
            }

    atomic_torch(pref_path, {'teacher': pref_by_qid})
    atomic_torch(tok_path, tok_by_qid)
    print(f'Saved V4-1b Prefix-512 pools ({len(pref_by_qid)} qids, layers={PREF512_LAYERS}) -> {pref_path}', flush=True)
    print(f'Saved Equal-Depth 2D token_states ({len(tok_by_qid)} qids, layers={TOKEN_STATE_LAYERS}) -> {tok_path}', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--candidates',
        type=Path,
        default=ROOT / 'outputs/step_6_summary/dapo_v1/probe_candidates/teacher_passing_from_probe1024.json',
    )
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'outputs/step_6_summary/dapo_v1')
    parser.add_argument('--stage', choices=('student', 'teacher', 'all'), default='all')
    args = parser.parse_args()

    configure_seed(SEED)
    if args.stage in ('student', 'all'):
        cand_data = read_json(args.candidates)
        probe_items = sample_student_until_64(cand_data['items'], args.out_dir)
    else:
        probe_items = read_json(args.out_dir / 'probe64' / 'probe_set.json')['items']
    if args.stage in ('teacher', 'all'):
        build_teacher_pools(probe_items, args.out_dir)


if __name__ == '__main__':
    main()
