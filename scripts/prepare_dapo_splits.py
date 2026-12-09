#!/usr/bin/env python3
"""Deterministically partition decontaminated DAPO-Math-17k into mutually exclusive
Probe-1024, Diag-1024, and nested All-Train (1024 / 4096 / 14336) OPD pools on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from transformers import AutoTokenizer

from steer_opd.direction_bank import file_sha256
from steer_opd.math_data import prompt_ids
from steer_opd.resumable_core import atomic_json, read_json
from steer_opd.training.benchmarks import benchmark_rows
from steer_opd.training.p0_protocol import REPETITION_STOP, graded_correct
from steer_opd.training.verl_entry import activate_verl

DEFAULT_CAMPAIGN = ROOT / 'outputs/step_1_rollout/dapo_teacher_16k_pp2_188_seed42'
DEFAULT_OUT_ROOT = ROOT / 'data/opd'
DEFAULT_PROBE_CACHE = ROOT / 'outputs/step_6_summary/dapo_v1/probe_candidates'
STUDENT_TOK = ROOT / 'assets/models/Qwen3-4B'
TEACHER_TOK = ROOT / 'assets/metadata/Qwen3.5-35B-A3B'
MAX_PROMPT_TOKENS = 1024


def write_question_pool(folder: Path, rows: list[dict], *, scope: str, is_train: bool) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    q_path = folder / 'questions_source.json'
    clean_rows = [
        {
            'id': r['id'],
            'question': r['question'],
            'question_hash': r['question_hash'],
            'answer': r['answer'],
            'source_id': r['source_id'],
            'source_rows': r['source_rows'],
        }
        for r in rows
    ]
    atomic_json(q_path, clean_rows)
    q_sha = file_sha256(q_path)
    ids = [r['id'] for r in clean_rows]
    meta = {
        'path': str(folder.relative_to(ROOT)),
        'questions': len(clean_rows),
        'questions_sha256': q_sha,
    }
    if is_train:
        train_ids_path = folder / 'train_ids.json'
        atomic_json(
            train_ids_path,
            {
                'schema': 'all_training_questions_v1',
                'train_ids': ids,
                'seed': 42,
                'source_sha256': q_sha,
                'uses_test': False,
                'scope': scope,
            },
        )
        meta['train_ids_sha256'] = file_sha256(train_ids_path)
    return meta


def slice_teacher_stats(rows: list[dict]) -> dict:
    n = len(rows)
    n_stop = sum(r['teacher_normal_stop'] for r in rows)
    n_ok = sum(r['teacher_correct'] for r in rows)
    n_ok_stop = sum(r['teacher_correct'] and r['teacher_normal_stop'] for r in rows)
    n_rep = sum(r['teacher_repeated'] for r in rows)
    n_len = sum(r['teacher_finish_reason'] == 'length' for r in rows)
    mean_tok = sum(r['teacher_tokens'] for r in rows) / n if n else 0.0
    return {
        'count': n,
        'teacher_normal_stop': n_stop,
        'teacher_normal_stop_rate': round(n_stop / n, 6) if n else 0.0,
        'teacher_correct': n_ok,
        'teacher_correct_and_stop': n_ok_stop,
        'teacher_correct_and_stop_rate': round(n_ok_stop / n, 6) if n else 0.0,
        'teacher_repeated': n_rep,
        'teacher_repeated_rate': round(n_rep / n, 6) if n else 0.0,
        'teacher_length': n_len,
        'teacher_mean_tokens': round(mean_tok, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument('--out-root', type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument('--probe-cache', type=Path, default=DEFAULT_PROBE_CACHE)
    args = parser.parse_args()

    activate_verl()
    manifest = read_json(args.campaign / 'data/manifest.json')
    q_file = args.campaign / 'data/questions_source.json'
    if file_sha256(q_file) != manifest['question_file_sha256']:
        raise ValueError('Decontaminated DAPO questions_source.json SHA-256 mismatch')
    raw_questions = read_json(q_file)
    if len(raw_questions) != manifest['kept_questions']:
        raise ValueError('Question count mismatch against DAPO manifest')
    q_by_id = {q['id']: q for q in raw_questions}
    if len(q_by_id) != len(raw_questions):
        raise ValueError('Duplicate question IDs in DAPO questions_source.json')

    s_tok = AutoTokenizer.from_pretrained(STUDENT_TOK, local_files_only=True)
    t_tok = AutoTokenizer.from_pretrained(TEACHER_TOK, local_files_only=True)

    rollout_file = args.campaign / 'teacher_rollouts.jsonl'
    valid = []
    excluded_long_prompt = []
    seen_rollouts = set()
    probe_teacher_texts = {}

    with rollout_file.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            qid = r['id']
            if qid not in q_by_id or qid in seen_rollouts:
                raise ValueError(f'Unexpected or duplicate teacher rollout ID: {qid}')
            seen_rollouts.add(qid)
            q = q_by_id[qid]
            s_plen = len(prompt_ids(s_tok, q['question'], enable_thinking=False))
            t_plen = len(prompt_ids(t_tok, q['question'], enable_thinking=False))
            if t_plen != len(r['prompt_token_ids']):
                raise ValueError(f'Teacher prompt token length mismatch on {qid}: {t_plen} vs {len(r["prompt_token_ids"])}')
            if max(s_plen, t_plen) > MAX_PROMPT_TOKENS:
                excluded_long_prompt.append({
                    'id': qid,
                    'student_prompt_tokens': s_plen,
                    'teacher_prompt_tokens': t_plen,
                })
                continue
            normal_stop = (r['finish_reason'] == 'stop' and r.get('stop_reason') != REPETITION_STOP)
            repeated = (r['finish_reason'] == 'repetition' or r.get('stop_reason') == REPETITION_STOP)
            correct = bool(graded_correct(r['text'], q['answer']))
            valid.append({
                **q,
                'student_prompt_tokens': s_plen,
                'teacher_prompt_tokens': t_plen,
                'teacher_tokens': len(r['token_ids']),
                'teacher_finish_reason': r['finish_reason'],
                'teacher_normal_stop': normal_stop,
                'teacher_repeated': repeated,
                'teacher_correct': correct,
            })
            if normal_stop and correct:
                probe_teacher_texts[qid] = {
                    'teacher_text': r['text'],
                    'teacher_tokens': len(r['token_ids']),
                }

    if len(seen_rollouts) != len(raw_questions):
        raise ValueError(f'Rollout count {len(seen_rollouts)} != question count {len(raw_questions)}')

    # Verify zero exact whitespace-normalized overlap with assets/datasets/{MATH-500, AIME2025}
    benchmark_rows(valid)

    # Canonical SHA-256 content-ID ascending order
    valid.sort(key=lambda x: x['id'])
    if len(valid) < 16384:
        raise ValueError(f'Expected at least 16384 prompt-valid DAPO questions, got {len(valid)}')

    probe_1024 = valid[0:1024]
    diag_1024 = valid[1024:2048]
    train_1024 = valid[2048:3072]
    train_4096 = valid[2048:6144]
    train_14336 = valid[2048:16384]
    overflow = valid[16384:]

    # Mutual exclusivity & nested prefix invariants
    s_probe = {r['id'] for r in probe_1024}
    s_diag = {r['id'] for r in diag_1024}
    s_train = {r['id'] for r in train_14336}
    s_over = {r['id'] for r in overflow}
    if (s_probe & s_diag) or (s_probe & s_train) or (s_diag & s_train) or ((s_probe | s_diag | s_train) & s_over):
        raise AssertionError('Split sets are not mutually exclusive')
    if [r['id'] for r in train_1024] != [r['id'] for r in train_4096[:1024]]:
        raise AssertionError('train_1024 is not an exact prefix of train_4096')
    if [r['id'] for r in train_4096] != [r['id'] for r in train_14336[:4096]]:
        raise AssertionError('train_4096 is not an exact prefix of train_14336')

    out_root = args.out_root
    m_probe = write_question_pool(out_root / 'dapo_probe_n1024_v1', probe_1024,
                                  scope='dapo_probe_sv_candidates_1024', is_train=False)
    m_diag = write_question_pool(out_root / 'dapo_diag_n1024_v1', diag_1024,
                                 scope='dapo_offline_diagnostics_1024', is_train=False)
    atomic_json(
        out_root / 'dapo_diag_n1024_v1' / 'diag_splits.json',
        {
            'fit_0_511': [r['id'] for r in diag_1024[:512]],
            'audit_512_1023': [r['id'] for r in diag_1024[512:]],
        },
    )
    m_t1024 = write_question_pool(out_root / 'dapo_n1024_all_train_v1', train_1024,
                                  scope='dapo_opd_all_train_nested_1024', is_train=True)
    m_t4096 = write_question_pool(out_root / 'dapo_n4096_all_train_v1', train_4096,
                                  scope='dapo_opd_all_train_nested_4096', is_train=True)
    m_t14336 = write_question_pool(out_root / 'dapo_n14336_all_train_v1', train_14336,
                                   scope='dapo_opd_all_train_nested_14336', is_train=True)

    # Save pre-graded teacher-passing probe candidates (from [0:1024) ONLY!) for fast dapo_probe64 construction
    args.probe_cache.mkdir(parents=True, exist_ok=True)
    probe_passing = []
    for r in probe_1024:
        if r['id'] in probe_teacher_texts:
            probe_passing.append({
                'id': r['id'],
                'question': r['question'],
                'gold': str(r['answer']).strip(),
                'teacher_text': probe_teacher_texts[r['id']]['teacher_text'],
                'teacher_tokens': probe_teacher_texts[r['id']]['teacher_tokens'],
            })
    probe_cand_file = args.probe_cache / 'teacher_passing_from_probe1024.json'
    atomic_json(
        probe_cand_file,
        {
            'schema': 'dapo_probe1024_teacher_passing_v1',
            'source_pool': m_probe['path'],
            'source_questions_sha256': m_probe['questions_sha256'],
            'total_probe_pool': len(probe_1024),
            'teacher_passing_count': len(probe_passing),
            'items': probe_passing,
        },
    )

    summary = {
        'schema': 'dapo_canonical_id_splits_v1',
        'ordering': 'ascending_by_dapo_sha256_id_after_dual_tokenizer_prompt_le_1024',
        'source_campaign': str(args.campaign.relative_to(ROOT)),
        'source_questions_sha256': manifest['question_file_sha256'],
        'decontaminated_unique_questions': len(raw_questions),
        'max_prompt_tokens': MAX_PROMPT_TOKENS,
        'excluded_long_prompts': excluded_long_prompt,
        'prompt_valid_questions': len(valid),
        'overflow_unassigned_16384_end': {
            'range': [16384, len(valid)],
            'count': len(overflow),
            'ids_sha256': hashlib.sha256(json.dumps([r['id'] for r in overflow]).encode()).hexdigest(),
        },
        'splits': {
            'probe_1024': {'range': [0, 1024], **m_probe, 'stats': slice_teacher_stats(probe_1024),
                           'teacher_passing_cache': str(probe_cand_file.relative_to(ROOT))},
            'diag_1024': {'range': [1024, 2048], **m_diag, 'stats': slice_teacher_stats(diag_1024)},
            'train_1024': {'range': [2048, 3072], **m_t1024, 'stats': slice_teacher_stats(train_1024)},
            'train_4096': {'range': [2048, 6144], **m_t4096, 'stats': slice_teacher_stats(train_4096)},
            'train_14336': {'range': [2048, 16384], **m_t14336, 'stats': slice_teacher_stats(train_14336)},
        },
    }
    manifest_out = out_root / 'dapo_splits_manifest_v1.json'
    atomic_json(manifest_out, summary)
    print(json.dumps(summary['splits'], indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
