#!/usr/bin/env python3
"""Offline A/B evaluation for V3 Closed-Loop Deficit-Gated L35 Slerp (EasySteer vLLM)."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.direction_bank import file_sha256
from steer_opd.easysteer_static import build_spec, fixed_prefix_scores
from steer_opd.experiment_runtime import StageCheckpoint, configure_seed
from steer_opd.p0_diagnostics import native_logprob_means
from steer_opd.p0_reference import CONTEXT, TEACHER, TOKENIZER
from steer_opd.p0_report import advantage_rows
from steer_opd.p0_s0_v2 import (
    OUTPUT as S0_V2_OUTPUT,
    _cond_name,
    _h16_entropy,
    _load_condition_scores,
)
from steer_opd.p0_scoring import load_scores
from steer_opd.p0_screen import OUTPUT as BASE_S0_OUTPUT, committed_file, load_codec
from steer_opd.resumable_core import ROOT, atomic_json, atomic_torch, digest, read_json
from steer_opd.stage_contracts import codec_key
from steer_opd.training.p0_protocol import SEED
from steer_opd.training.sleep_engine import create_sleep_engine


VARIANT = 'D_probe64_paired'
LAYER = '35'
OPERATOR = 'deficit_slerp'
ALPHAS = (0.20, 0.30, 0.40, 0.50)


def _fast_span_means(arr_np, starts, ends):
    """Vectorized span means via float64 prefix sums."""
    cs = np.empty(len(arr_np) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(arr_np, dtype=np.float64, out=cs[1:])
    return (cs[ends] - cs[starts]) / (ends - starts)


def _pearson_np(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 1e-12 else 0.0


def main():
    configure_seed(SEED)
    output = ROOT / S0_V2_OUTPUT
    base_s0 = ROOT / BASE_S0_OUTPUT

    trajectory_path = committed_file(base_s0 / 'alignment', 'trajectories.pt')
    bank_path = committed_file(output / 'directions', 'directions.pt')
    geometry_path = committed_file(output / 'directions', 'geometry.json')
    gradient_path = committed_file(base_s0 / 'gradients', 'cosine.json')
    rollouts_path = committed_file(base_s0 / 'graded', 'rollouts.json')

    trajectories = torch.load(trajectory_path, weights_only=True, map_location='cpu')
    bank = torch.load(bank_path, weights_only=True, map_location='cpu')
    geometry = read_json(geometry_path)
    mode = read_json(gradient_path)['alignment']
    rolls_audit = [r for r in read_json(rollouts_path)[512:] if not r['repeated_without_eos']]
    assert len(rolls_audit) == len(trajectories) == 480

    native_rows = [row['native']['teacher'] for row in trajectories]
    teacher_id = checkpoint_content_id(ROOT / TEACHER)
    codec = load_codec(TOKENIZER)
    codec_id = codec_key(codec)

    mu_t = bank[LAYER]['reference_centroid'][VARIANT].float()
    v_style = bank[LAYER]['style'][VARIANT].float()
    norm_d = float(geometry[LAYER]['style'][VARIANT]['mean_displacement_norm'])
    mu_s = mu_t + norm_d * v_style

    base_binding = digest({
        'schema': 'v3_deficit_slerp_ab_v1',
        'code': file_sha256(Path(__file__)),
        'trajectories': file_sha256(trajectory_path),
        'bank': file_sha256(bank_path),
        'teacher': teacher_id,
        'codec': codec_id,
        'context': CONTEXT,
        'norm_d': round(norm_d, 6),
    })

    specs = [(_cond_name(VARIANT, LAYER, OPERATOR, alpha), alpha) for alpha in ALPHAS]
    stages = {
        name: StageCheckpoint(output / 'scores' / name, digest({'base': base_binding, 'cond': name}))
        for name, _ in specs
    }

    pending = [(name, alpha) for name, alpha in specs if not stages[name].load()]
    if pending:
        engine = create_sleep_engine(
            ROOT / TEACHER,
            codec.support_size,
            max_model_len=CONTEXT,
            tensor_parallel_size=1,
            memory=0.90,
            enforce_eager=True,
            disable_autotune=True,
        )
        pair_payload = {int(LAYER): (mu_t, mu_s)}
        for idx, (name, alpha) in enumerate(pending, 1):
            req_specs = [
                build_spec(
                    r,
                    [True] * len(r['token_ids']),
                    pair_payload,
                    operator=OPERATOR,
                    alpha=alpha,
                    mode='fixed_prefix',
                )
                for r in native_rows
            ]
            scored = fixed_prefix_scores(engine, native_rows, req_specs, k=16, include_sampled=True)
            # Single-trajectory GDN glitch guard
            fixed_count = 0
            for i, item in enumerate(scored):
                t_mean = float(item['sampled_logps'].float().mean())
                s_mean = float(np.mean(trajectories[i]['student_raw']))
                if t_mean < -5.0 and s_mean > -1.0:
                    rescore = fixed_prefix_scores(engine, [native_rows[i]], [req_specs[i]], k=16, include_sampled=True)[0]
                    scored[i] = rescore
                    fixed_count += 1
            packed = [{'logps': item['sampled_logps'], 'h16': _h16_entropy(item['logps'])} for item in scored]
            path = stages[name].output / 'scores.pt'
            atomic_torch(path, packed)
            stages[name].commit(
                [path],
                trajectories=len(packed),
                model_content_id=teacher_id,
                gdn_glitches_rescored=fixed_count,
            )
            print(f'Deficit-Slerp [{idx}/{len(pending)}] {name} done (rescored={fixed_count})', flush=True)

    # Vectorized ESC + RA-Margin comparison (ALL 479 & NORMAL_EOS 337)
    student_es = _load_condition_scores(output / 'scores' / 'student_easysteer')
    van = _load_condition_scores(output / 'scores' / 'vanilla_easysteer')
    ref = load_scores(base_s0, 'reference')
    rows = [r for r in advantage_rows(trajectories, van, ref, mode) if r['index'] != 247]

    # Precompute vectorized alignment index arrays once
    pre = []
    for row in rows:
        i = row['index']
        units = [u for u in trajectories[i]['alignment']['units'] if u['valid']]
        s_starts = np.array([u['ranges']['student'][0] for u in units], dtype=np.int64)
        s_ends = np.array([u['ranges']['student'][1] for u in units], dtype=np.int64)
        t_starts = np.array([u['ranges']['teacher'][0] for u in units], dtype=np.int64)
        t_ends = np.array([u['ranges']['teacher'][1] for u in units], dtype=np.int64)
        strict_mask = ((s_ends - s_starts) == 1) & ((t_ends - t_starts) == 1)
        sh_np = student_es[i]['h16'].float().numpy()
        s_h_spans = _fast_span_means(sh_np, s_starts, s_ends)
        pre.append({
            'row': row,
            'idx': i,
            'normal_eos': bool(rolls_audit[i]['normal_eos']),
            't_starts': t_starts,
            't_ends': t_ends,
            'strict_mask': strict_mask,
            's_h_spans': s_h_spans,
            's_h_strict': s_h_spans[strict_mask],
            'student_lp': row['student'].float().numpy(),
            'compass_adv': row['compass'].float().numpy(),
        })

    compare_conds = [
        'vanilla_easysteer',
        'D_probe64_paired_l35_slerp_0.15',
        'D_probe64_paired_l35_slerp_0.2',
        *[name for name, _ in specs],
    ]

    summary = {}
    print('\n=== V3 Deficit-Gated L35 Slerp vs Vanilla & Constant L35 Slerp ===')
    hdr = (
        f'{"Condition":38s} | {"ESC_med":>7s} {"ESC_avg":>7s} {"ESC_1:1":>7s} '
        f'| {"ALL_RA":>7s} {"ALL_sQ":>7s} | {"EOS_RA":>7s} {"EOS_sQ":>7s} | {"Comp_r":>6s}'
    )
    print(hdr)
    print('-' * len(hdr))

    for cond in compare_conds:
        ctrl = van if cond == 'vanilla_easysteer' else _load_condition_scores(output / 'scores' / cond)
        esc_all, esc_strict = [], []
        all_c, all_w, eos_c, eos_w = [], [], [], []
        by_q_all = defaultdict(lambda: {True: [], False: []})
        by_q_eos = defaultdict(lambda: {True: [], False: []})
        flat_cand, flat_comp = [], []

        for item in pre:
            i = item['idx']
            row = item['row']
            th_np = ctrl[i]['h16'].float().numpy()
            t_h_spans = _fast_span_means(th_np, item['t_starts'], item['t_ends'])
            esc_all.append(_pearson_np(item['s_h_spans'], t_h_spans))
            esc_strict.append(_pearson_np(item['s_h_strict'], t_h_spans[item['strict_mask']]))

            t_lp = native_logprob_means(trajectories[i]['alignment'], 'teacher', ctrl[i]['logps'])[row['mask']].float().numpy()
            cand = t_lp - item['student_lp']
            m_cand = float(cand.mean())
            flat_cand.append(cand)
            flat_comp.append(item['compass_adv'])

            (all_c if row['correct'] else all_w).append(m_cand)
            by_q_all[row['question_id']][row['correct']].append(m_cand)
            if item['normal_eos']:
                (eos_c if row['correct'] else eos_w).append(m_cand)
                by_q_eos[row['question_id']][row['correct']].append(m_cand)

        def _sq(by_q):
            diffs = [float(np.mean(d[True]) - np.mean(d[False])) for d in by_q.values() if d[True] and d[False]]
            return float(np.mean(diffs)), sum(1 for x in diffs if x > 0), len(diffs)

        all_ra = float(np.mean(all_c) - np.mean(all_w))
        all_sq, all_pos, all_nq = _sq(by_q_all)
        eos_ra = float(np.mean(eos_c) - np.mean(eos_w))
        eos_sq, eos_pos, eos_nq = _sq(by_q_eos)
        comp_r = _pearson_np(np.concatenate(flat_cand), np.concatenate(flat_comp))

        rec = {
            'esc_st_median': float(np.median(esc_all)),
            'esc_st_mean': float(np.mean(esc_all)),
            'esc_st_strict_median': float(np.median(esc_strict)),
            'all479_ra_all': all_ra,
            'all479_ra_sameq': all_sq,
            'all479_posq': f'{all_pos}/{all_nq}',
            'eos337_ra_all': eos_ra,
            'eos337_ra_sameq': eos_sq,
            'eos337_posq': f'{eos_pos}/{eos_nq}',
            'compass_pearson': comp_r,
            'all479_correct_mean': float(np.mean(all_c)),
            'all479_wrong_mean': float(np.mean(all_w)),
            'eos337_correct_mean': float(np.mean(eos_c)),
            'eos337_wrong_mean': float(np.mean(eos_w)),
        }
        summary[cond] = rec
        print(
            f'{cond:38s} | {rec["esc_st_median"]:7.4f} {rec["esc_st_mean"]:7.4f} {rec["esc_st_strict_median"]:7.4f} '
            f'| {all_ra:+7.4f} {all_sq:+7.4f} | {eos_ra:+7.4f} {eos_sq:+7.4f} | {comp_r:6.4f}',
            flush=True,
        )

    out_path = output / 'offline_report' / 'v3_deficit_ab.json'
    atomic_json(out_path, summary)
    print(f'\nSaved V3 Deficit-Slerp A/B summary to {out_path}', flush=True)


if __name__ == '__main__':
    main()
