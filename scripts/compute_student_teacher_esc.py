#!/usr/bin/env python3
"""Compute original-paper Student-Teacher ESC alongside global and within-question RA-Margin."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.direction_bank import file_sha256
from steer_opd.easysteer_static import fixed_prefix_scores
from steer_opd.experiment_runtime import StageCheckpoint, configure_seed
from steer_opd.p0_diagnostics import native_logprob_means, pearson
from steer_opd.p0_report import advantage_rows
from steer_opd.p0_s0_v2 import OUTPUT as S0_V2_OUTPUT, _h16_entropy, _load_condition_scores
from steer_opd.p0_scoring import load_scores
from steer_opd.p0_screen import OUTPUT as BASE_S0_OUTPUT, STUDENT, STUDENT_MAX_NEW, committed_file, load_codec
from steer_opd.resumable_core import ROOT, atomic_json, atomic_torch, digest, read_json
from steer_opd.stage_contracts import codec_key
from steer_opd.training.p0_protocol import SEED
from steer_opd.training.sleep_engine import create_sleep_engine


CONDITIONS = (
    'vanilla_easysteer',
    'D_probe64_paired_l29_slerp_0.02',
    'D_probe64_paired_l29_slerp_0.03',
    'D_probe64_paired_l29_slerp_0.05',
    'D_probe64_paired_l29_norm_add_0.03',
    'D_probe64_paired_l29_norm_add_0.05',
    'D_probe64_paired_l35_slerp_0.02',
    'D_probe64_paired_l35_slerp_0.03',
    'D_probe64_paired_l35_slerp_0.05',
    'D_probe64_paired_l35_slerp_0.1',
    'D_probe64_paired_l35_slerp_0.15',
    'D_probe64_paired_l35_slerp_0.2',
    'D_probe64_paired_l35_slerp_0.3',
    'D_probe64_paired_l35_slerp_0.4',
    'D_probe64_paired_l35_norm_add_0.05',
    'D_probe64_paired_l39_slerp_0.03',
    'D_probe64_paired_l39_slerp_0.05',
    'D_probe64_paired_l39_slerp_0.1',
    'D_probe64_paired_l39_slerp_0.15',
    'D_probe64_paired_l39_slerp_0.2',
    'D_probe64_paired_l39_slerp_0.3',
    'A_unfiltered_l35_slerp_0.03',
    'B_health_only_l35_slerp_0.03',
    'C_fit_paired_l35_slerp_0.03',
)


def align_entropies(alignment, student_h, teacher_h, *, strict_only=False):
    s_vals, t_vals = [], []
    for unit in alignment['units']:
        if not unit['valid']:
            continue
        s0, s1 = unit['ranges']['student']
        t0, t1 = unit['ranges']['teacher']
        if strict_only and (s1 - s0 != 1 or t1 - t0 != 1):
            continue
        s_vals.append(float(student_h[s0:s1].mean()))
        t_vals.append(float(teacher_h[t0:t1].mean()))
    return s_vals, t_vals


def main():
    configure_seed(SEED)
    base_s0 = ROOT / BASE_S0_OUTPUT
    output = ROOT / S0_V2_OUTPUT

    trajectory_path = committed_file(base_s0 / 'alignment', 'trajectories.pt')
    trajectories = torch.load(trajectory_path, weights_only=True, map_location='cpu')
    student_id = checkpoint_content_id(ROOT / STUDENT)
    codec = load_codec(STUDENT)
    codec_id = codec_key(codec)

    student_stage = StageCheckpoint(
        output / 'scores' / 'student_easysteer',
        digest({
            'schema': 'student_h16_v1',
            'code': file_sha256(Path(__file__)),
            'trajectories': file_sha256(trajectory_path),
            'student': student_id,
            'codec': codec_id,
        }),
    )
    if not student_stage.load():
        student_rows = [
            {'id': f's{i}', 'prompt_token_ids': row['student_prompt'],
             'token_ids': row['alignment']['source_token_ids']}
            for i, row in enumerate(trajectories)
        ]
        max_len = max(len(r['prompt_token_ids']) + len(r['token_ids']) for r in student_rows) + 1
        engine = create_sleep_engine(ROOT / STUDENT, codec.support_size,
                                     max_model_len=max(1024 + STUDENT_MAX_NEW, max_len),
                                     tensor_parallel_size=1, memory=0.80, enforce_eager=True,
                                     disable_autotune=True)
        scored = fixed_prefix_scores(engine, student_rows, [False] * len(student_rows),
                                     k=16, include_sampled=True)
        packed = [{'logps': item['sampled_logps'], 'h16': _h16_entropy(item['logps'])} for item in scored]
        path = student_stage.output / 'scores.pt'
        atomic_torch(path, packed)
        student_stage.commit([path], trajectories=len(packed), model_content_id=student_id)
        print(f'Student H16 prefill done ({len(packed)} trajectories)', flush=True)

    student_es = _load_condition_scores(output / 'scores' / 'student_easysteer')
    van = _load_condition_scores(output / 'scores' / 'vanilla_easysteer')
    ref = load_scores(base_s0, 'reference')
    mode = read_json(base_s0 / 'gradients/cosine.json')['alignment']
    # Uniformly exclude single vLLM GDN glitch #247 across all conditions
    rows = [r for r in advantage_rows(trajectories, van, ref, mode) if r['index'] != 247]

    summary = {}
    van_st_med = None
    van_st_mean = None
    print('\n=== Original Paper Student-Teacher ESC + Global/Same-Question RA-Margin ===')
    for cond in CONDITIONS:
        ctrl = van if cond == 'vanilla_easysteer' else _load_condition_scores(output / 'scores' / cond)
        st_spans, st_strict = [], []
        pos, neg = [], []
        by_q = defaultdict(lambda: ([], []))
        for r in rows:
            i = r['index']
            al = trajectories[i]['alignment']
            sh = student_es[i]['h16']
            th = ctrl[i]['h16']
            s1, t1 = align_entropies(al, sh, th, strict_only=False)
            c1 = pearson(s1, t1)
            if c1 is not None:
                st_spans.append(c1)
            s2, t2 = align_entropies(al, sh, th, strict_only=True)
            c2 = pearson(s2, t2)
            if c2 is not None:
                st_strict.append(c2)
            adv = native_logprob_means(al, 'teacher', ctrl[i]['logps'])[r['mask']] - r['student']
            val = float(adv.double().mean())
            if r['correct']:
                pos.append(val); by_q[r['question_id']][0].append(val)
            else:
                neg.append(val); by_q[r['question_id']][1].append(val)
        st_med = float(np.median(st_spans))
        st_mean = float(np.mean(st_spans))
        st_strict_med = float(np.median(st_strict))
        ra_all = float(np.mean(pos) - np.mean(neg))
        ra_sq = float(np.mean([np.mean(p) - np.mean(n) for p, n in by_q.values() if p and n]))
        if van_st_med is None:
            van_st_med, van_st_mean = st_med, st_mean
        summary[cond] = {
            'esc_median': st_med,
            'esc_mean': st_mean,
            'esc_strict_median': st_strict_med,
            'esc_median_delta': st_med - van_st_med,
            'esc_mean_delta': st_mean - van_st_mean,
            'ra_all': ra_all,
            'ra_same_q': ra_sq,
        }
        short = cond.replace('D_probe64_paired_', 'D_')
        print(f'{short:28s} | ESC(med/mean)={st_med:.4f} ({st_med-van_st_med:+.4f}) / {st_mean:.4f} ({st_mean-van_st_mean:+.4f}) '
              f'| strict={st_strict_med:.4f} '
              f'| RA_all={ra_all:+.4f} | RA_sameQ={ra_sq:+.4f}')

    out_path = output / 'offline_report' / 'esc_st_summary.json'
    atomic_json(out_path, summary)
    print(f'\nSaved to {out_path}', flush=True)


if __name__ == '__main__':
    main()
