#!/usr/bin/env python3
"""Check Smooth-Deficit L35 Slerp inside the safe capability frontier (alpha_0 = 0.08, 0.12, 0.16)."""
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
from steer_opd.p0_s0_v2 import OUTPUT as S0_V2_OUTPUT, _h16_entropy, _load_condition_scores
from steer_opd.p0_scoring import load_scores
from steer_opd.p0_screen import OUTPUT as BASE_S0_OUTPUT, committed_file, load_codec
from steer_opd.resumable_core import ROOT, atomic_json, atomic_torch, digest, read_json
from steer_opd.stage_contracts import codec_key
from steer_opd.training.p0_protocol import SEED
from steer_opd.training.sleep_engine import create_sleep_engine


VARIANT = 'D_probe64_paired'
ALPHAS = (0.08, 0.12, 0.16)


def _fast_span_means(arr_np, starts, ends):
    cs = np.empty(len(arr_np) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(arr_np, dtype=np.float64, out=cs[1:])
    return (cs[ends] - cs[starts]) / (ends - starts)


def _pearson_np(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean(); b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 1e-12 else 0.0


def main():
    configure_seed(SEED)
    output = ROOT / S0_V2_OUTPUT
    base_s0 = ROOT / BASE_S0_OUTPUT

    trajectory_path = committed_file(base_s0 / 'alignment', 'trajectories.pt')
    bank_path = committed_file(output / 'directions', 'directions.pt')
    geometry_path = committed_file(output / 'directions', 'geometry.json')
    mode = read_json(committed_file(base_s0 / 'gradients', 'cosine.json'))['alignment']
    rolls_audit = [r for r in read_json(committed_file(base_s0 / 'graded', 'rollouts.json'))[512:] if not r['repeated_without_eos']]

    trajectories = torch.load(trajectory_path, weights_only=True, map_location='cpu')
    bank = torch.load(bank_path, weights_only=True, map_location='cpu')
    geometry = read_json(geometry_path)
    native_rows = [row['native']['teacher'] for row in trajectories]
    teacher_id = checkpoint_content_id(ROOT / TEACHER)
    codec = load_codec(TOKENIZER)
    codec_id = codec_key(codec)

    mu_t = bank['35']['reference_centroid'][VARIANT].float()
    v35 = bank['35']['style'][VARIANT].float()
    norm_d = float(geometry['35']['style'][VARIANT]['mean_displacement_norm'])
    mu_s_2x = mu_t + 2.0 * norm_d * v35

    base_binding = digest({
        'schema': 'v3_safe_smooth_deficit_v1',
        'trajectories': file_sha256(trajectory_path),
        'bank': file_sha256(bank_path),
        'teacher': teacher_id,
        'codec': codec_id,
        'context': CONTEXT,
    })

    candidates = [(f'v3_smooth_deficit_l35_{a:g}', a) for a in ALPHAS]
    stages = {name: StageCheckpoint(output / 'scores' / name, digest({'base': base_binding, 'cond': name})) for name, _ in candidates}
    pending = [(name, a) for name, a in candidates if not stages[name].load()]
    if pending:
        engine = create_sleep_engine(ROOT / TEACHER, codec.support_size, max_model_len=CONTEXT,
                                     tensor_parallel_size=1, memory=0.90, enforce_eager=True, disable_autotune=True)
        payload = {35: (mu_t, mu_s_2x)}
        for idx, (name, a) in enumerate(pending, 1):
            req_specs = [build_spec(r, [True] * len(r['token_ids']), payload, operator='deficit_slerp', alpha=a, mode='fixed_prefix')
                         for r in native_rows]
            scored = fixed_prefix_scores(engine, native_rows, req_specs, k=16, include_sampled=True)
            fixed_count = 0
            for i, item in enumerate(scored):
                if float(item['sampled_logps'].float().mean()) < -5.0 and float(np.mean(trajectories[i]['student_raw'])) > -1.0:
                    scored[i] = fixed_prefix_scores(engine, [native_rows[i]], [req_specs[i]], k=16, include_sampled=True)[0]
                    fixed_count += 1
            packed = [{'logps': item['sampled_logps'], 'h16': _h16_entropy(item['logps'])} for item in scored]
            path = stages[name].output / 'scores.pt'
            atomic_torch(path, packed)
            stages[name].commit([path], trajectories=len(packed), model_content_id=teacher_id, gdn_glitches_rescored=fixed_count)
            print(f'Safe Smooth-Deficit [{idx}/{len(pending)}] {name} done (rescored={fixed_count})', flush=True)

    student_es = _load_condition_scores(output / 'scores' / 'student_easysteer')
    van = _load_condition_scores(output / 'scores' / 'vanilla_easysteer')
    ref = load_scores(base_s0, 'reference')
    rows = [r for r in advantage_rows(trajectories, van, ref, mode) if r['index'] != 247]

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
            'row': row, 'idx': i, 'normal_eos': bool(rolls_audit[i]['normal_eos']),
            't_starts': t_starts, 't_ends': t_ends, 'strict_mask': strict_mask,
            's_h_spans': s_h_spans, 's_h_strict': s_h_spans[strict_mask],
            'student_lp': row['student'].float().numpy(), 'compass_adv': row['compass'].float().numpy(),
        })

    compare = [
        'vanilla_easysteer',
        'D_probe64_paired_l35_slerp_0.05',
        'D_probe64_paired_l35_slerp_0.1',
        *[name for name, _ in candidates],
        'v3_smooth_deficit_l35_0.3',
    ]
    summary = {}
    print('\n=== Safe-Frontier Comparison: Constant vs Smooth-Deficit L35 Slerp ===')
    hdr = f'{"Condition":34s} | {"ESC_med":>7s} {"ESC_avg":>7s} | {"ALL_RA":>7s} {"ALL_sQ":>7s} | {"EOS_RA":>7s} {"EOS_sQ":>7s} | {"Comp_r":>6s}'
    print(hdr); print('-' * len(hdr))
    for cond in compare:
        ctrl = van if cond == 'vanilla_easysteer' else _load_condition_scores(output / 'scores' / cond)
        esc_all, all_c, all_w, eos_c, eos_w, fc, fcomp = [], [], [], [], [], [], []
        bqa = defaultdict(lambda: {True: [], False: []}); bqe = defaultdict(lambda: {True: [], False: []})
        for item in pre:
            i, row = item['idx'], item['row']
            t_h = _fast_span_means(ctrl[i]['h16'].float().numpy(), item['t_starts'], item['t_ends'])
            esc_all.append(_pearson_np(item['s_h_spans'], t_h))
            t_lp = native_logprob_means(trajectories[i]['alignment'], 'teacher', ctrl[i]['logps'])[row['mask']].float().numpy()
            cand = t_lp - item['student_lp']
            m = float(cand.mean())
            fc.append(cand); fcomp.append(item['compass_adv'])
            (all_c if row['correct'] else all_w).append(m)
            bqa[row['question_id']][row['correct']].append(m)
            if item['normal_eos']:
                (eos_c if row['correct'] else eos_w).append(m)
                bqe[row['question_id']][row['correct']].append(m)
        def _sq(bq):
            ds = [float(np.mean(d[True]) - np.mean(d[False])) for d in bq.values() if d[True] and d[False]]
            return float(np.mean(ds))
        rec = {
            'esc_st_median': float(np.median(esc_all)), 'esc_st_mean': float(np.mean(esc_all)),
            'all479_ra_all': float(np.mean(all_c) - np.mean(all_w)), 'all479_ra_sameq': _sq(bqa),
            'eos337_ra_all': float(np.mean(eos_c) - np.mean(eos_w)), 'eos337_ra_sameq': _sq(bqe),
            'compass_pearson': _pearson_np(np.concatenate(fc), np.concatenate(fcomp)),
        }
        summary[cond] = rec
        print(f'{cond:34s} | {rec["esc_st_median"]:7.4f} {rec["esc_st_mean"]:7.4f} | {rec["all479_ra_all"]:+7.4f} {rec["all479_ra_sameq"]:+7.4f} | {rec["eos337_ra_all"]:+7.4f} {rec["eos337_ra_sameq"]:+7.4f} | {rec["compass_pearson"]:6.4f}', flush=True)

    out_path = output / 'offline_report' / 'v3_safe_deficit_ab.json'
    atomic_json(out_path, summary)
    print(f'Saved {out_path}', flush=True)


if __name__ == '__main__':
    main()
