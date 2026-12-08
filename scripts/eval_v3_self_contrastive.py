#!/usr/bin/env python3
"""Offline ESC + RA-Margin benchmark for BOTH unified SV-core schemes:
  - Scheme 1: Dynamic Steer-CompassOPD   A_t = log p_{T(+v)}(y_t|x) - log p_Ref0.8B(y_t|x)
  - Scheme 2a: Self-Contrastive Asym     A_t = log p_{T(+v)}(y_t|x) - log p_{T(0)}(y_t|x_masked)
  - Scheme 2b: Self-Contrastive Sym      A_t = log p_{T(+v)}(y_t|x) - log p_{T(+v)}(y_t|x_masked)
Zero verifier labels are used in any advantage formula (non-circular audit on 479 held-out S0-v2 trajs).
"""
import math
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import torch

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.direction_bank import file_sha256
from steer_opd.easysteer_static import build_spec, fixed_prefix_scores
from steer_opd.experiment_runtime import StageCheckpoint, configure_seed
from steer_opd.math_data import prompt_ids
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


MASKED_QUESTION = "Solve the following math problem."


def _fast_span_means(arr_np, starts, ends):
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


def _evaluate_formula(name, pre, trajectories, t_ctrl, base_mode, base_ctrl=None):
    """Evaluate ESC + non-circular RA-Margin across 479 S0-v2 held-out trajectories."""
    esc_all, all_c, all_w, eos_c, eos_w = [], [], [], [], []
    fc, fcomp, fht, adv_means = [], [], [], []
    bq_all = defaultdict(lambda: {True: [], False: []})
    bq_eos = defaultdict(lambda: {True: [], False: []})

    for item in pre:
        i, row = item['idx'], item['row']
        th_raw = t_ctrl[i]['h16'].float().numpy()
        fht.append(th_raw)
        esc_all.append(_pearson_np(item['s_h_spans'], _fast_span_means(th_raw, item['t_starts'], item['t_ends'])))

        t_lp = native_logprob_means(trajectories[i]['alignment'], 'teacher', t_ctrl[i]['logps'])[row['mask']].float().numpy()
        if base_mode == 'student':
            b_lp = item['student_lp']
        elif base_mode == 'ref':
            b_lp = item['ref_lp']
        elif base_mode == 'masked_teacher':
            b_lp = native_logprob_means(trajectories[i]['alignment'], 'teacher', base_ctrl[i]['logps'])[row['mask']].float().numpy()
        else:
            raise ValueError(f'Unknown base_mode: {base_mode}')

        cand = t_lp - b_lp
        m = float(cand.mean())
        fc.append(cand)
        fcomp.append(item['compass_adv'])
        adv_means.append(m)
        (all_c if row['correct'] else all_w).append(m)
        bq_all[row['question_id']][row['correct']].append(m)
        if item['normal_eos']:
            (eos_c if row['correct'] else eos_w).append(m)
            bq_eos[row['question_id']][row['correct']].append(m)

    sq_all = [float(np.mean(v[True]) - np.mean(v[False])) for v in bq_all.values() if v[True] and v[False]]
    sq_eos = [float(np.mean(v[True]) - np.mean(v[False])) for v in bq_eos.values() if v[True] and v[False]]
    cand_cat = np.concatenate(fc)
    comp_cat = np.concatenate(fcomp)

    return {
        'name': name,
        'esc': float(np.mean(esc_all)),
        'compass_r': _pearson_np(cand_cat, comp_cat),
        'all_ra': float(np.mean(all_c) - np.mean(all_w)),
        'all_sq': float(np.mean(sq_all)),
        'eos_ra': float(np.mean(eos_c) - np.mean(eos_w)),
        'eos_sq': float(np.mean(sq_eos)),
        'all_c_mean': float(np.mean(all_c)),
        'all_w_mean': float(np.mean(all_w)),
        'adv_std': float(np.std(cand_cat)),
        'adv_pos_frac': float(np.mean(cand_cat > 0.0)),
        'teacher_h16': float(np.mean(np.concatenate(fht))),
    }


def main():
    configure_seed(SEED)
    output = ROOT / S0_V2_OUTPUT
    base_s0 = ROOT / BASE_S0_OUTPUT

    trajectory_path = committed_file(base_s0 / 'alignment', 'trajectories.pt')
    mode = read_json(committed_file(base_s0 / 'gradients', 'cosine.json'))['alignment']
    rolls_audit = [r for r in read_json(committed_file(base_s0 / 'graded', 'rollouts.json'))[512:] if not r['repeated_without_eos']]

    trajectories = torch.load(trajectory_path, weights_only=True, map_location='cpu')
    native_rows = [row['native']['teacher'] for row in trajectories]
    teacher_id = checkpoint_content_id(ROOT / TEACHER)
    codec = load_codec(TOKENIZER)
    codec_id = codec_key(codec)

    # Load pre-cached Prefix-512 directions from pools/v3_late_and_prefix512/pools.pt
    pool_path = committed_file(output / 'pools' / 'v3_late_and_prefix512', 'pools.pt')
    pdata = torch.load(pool_path, map_location='cpu', weights_only=True)
    qids = pdata['qids']
    pref_dirs = {}
    for l in (31, 33, 35, 36, 37, 38, 39):
        dp = torch.stack([pdata['pref_s'][l][q] - pdata['pref_t'][l][q] for q in qids]).mean(0)
        pref_dirs[l] = dp / dp.norm()

    # Build prompt-masked teacher rows: replace question text with MASKED_QUESTION, keep token_ids 100% identical
    masked_prompt = prompt_ids(codec.tokenizer, MASKED_QUESTION, enable_thinking=False)
    masked_rows = [
        {**r, 'prompt_token_ids': masked_prompt}
        for r in native_rows
    ]
    print(f'Masked prompt token length: {len(masked_prompt)} (vs original prompt[0]: {len(native_rows[0]["prompt_token_ids"])})', flush=True)

    # New score passes needed (all other Prefix-512 full-prompt scores are already cached!)
    # Format: (cond_name, rows_to_score, layers, alpha)  -- alpha=0 means unsteered
    score_jobs = [
        ('v3_pref512_l35_slerp_0.03', native_rows, (35,), 0.03),
        ('v3_masked_teacher_vanilla', masked_rows, (), 0.0),
        ('v3_masked_teacher_pref512_l35_0.03', masked_rows, (35,), 0.03),
        ('v3_masked_teacher_pref512_l35_0.05', masked_rows, (35,), 0.05),
        ('v3_masked_teacher_pref512_l35_0.1', masked_rows, (35,), 0.10),
        ('v3_masked_teacher_late4_pref512_0.03', masked_rows, (35, 36, 37, 38), 0.03),
    ]

    base_binding = digest({
        'schema': 'v3_self_contrastive_v1',
        'trajectories': file_sha256(trajectory_path),
        'pools': file_sha256(pool_path),
        'teacher': teacher_id,
        'codec': codec_id,
        'masked_question': MASKED_QUESTION,
        'context': CONTEXT,
    })
    stages = {
        name: StageCheckpoint(output / 'scores' / name, digest({'base': base_binding, 'cond': name}))
        for name, *_ in score_jobs
    }
    pending = [job for job in score_jobs if not stages[job[0]].load()]

    if pending:
        engine = create_sleep_engine(
            ROOT / TEACHER, codec.support_size, max_model_len=CONTEXT,
            tensor_parallel_size=1, memory=0.90, enforce_eager=True, disable_autotune=True,
        )
        for idx, (name, rows_in, layers, alpha) in enumerate(pending, 1):
            if alpha == 0.0 or not layers:
                req_specs = [False] * len(rows_in)
            else:
                payload = {l: pref_dirs[l] for l in layers}
                req_specs = [
                    build_spec(r, [True] * len(r['token_ids']), payload, operator='slerp', alpha=alpha, mode='fixed_prefix')
                    for r in rows_in
                ]
            scored = fixed_prefix_scores(engine, rows_in, req_specs, k=16, include_sampled=True)
            fixed_count = 0
            for i, item in enumerate(scored):
                if float(item['sampled_logps'].float().mean()) < -5.0 and float(np.mean(trajectories[i]['student_raw'])) > -1.0:
                    scored[i] = fixed_prefix_scores(engine, [rows_in[i]], [req_specs[i]], k=16, include_sampled=True)[0]
                    fixed_count += 1
            packed = [{'logps': item['sampled_logps'], 'h16': _h16_entropy(item['logps'])} for item in scored]
            path = stages[name].output / 'scores.pt'
            atomic_torch(path, packed)
            stages[name].commit([path], trajectories=len(packed), model_content_id=teacher_id, gdn_glitches_rescored=fixed_count)
            print(f'SelfContrastive [{idx}/{len(pending)}] {name} done (rescored={fixed_count})', flush=True)

    # Load all scores needed for the unified two-scheme comparison table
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
        sh_np = student_es[i]['h16'].float().numpy()
        s_h_spans = _fast_span_means(sh_np, s_starts, s_ends)
        s_lp = row['student'].float().numpy()
        r_lp = native_logprob_means(trajectories[i]['alignment'], 'reference', ref[i]['logps'])[row['mask']].float().numpy()
        pre.append({
            'row': row, 'idx': i, 'normal_eos': bool(rolls_audit[i]['normal_eos']),
            't_starts': t_starts, 't_ends': t_ends, 's_h_spans': s_h_spans,
            'student_lp': s_lp, 'ref_lp': r_lp, 'compass_adv': row['compass'].float().numpy(),
        })

    cache = {
        'vanilla': van,
        'pref512_l35_0.03': _load_condition_scores(output / 'scores' / 'v3_pref512_l35_slerp_0.03'),
        'pref512_l35_0.05': _load_condition_scores(output / 'scores' / 'v3_pref512_l35_slerp_0.05'),
        'pref512_l35_0.10': _load_condition_scores(output / 'scores' / 'v3_pref512_l35_slerp_0.1'),
        'pref512_late4_0.03': _load_condition_scores(output / 'scores' / 'v3_late4_pref512_slerp_0.03'),
        'masked_vanilla': _load_condition_scores(output / 'scores' / 'v3_masked_teacher_vanilla'),
        'masked_l35_0.03': _load_condition_scores(output / 'scores' / 'v3_masked_teacher_pref512_l35_0.03'),
        'masked_l35_0.05': _load_condition_scores(output / 'scores' / 'v3_masked_teacher_pref512_l35_0.05'),
        'masked_l35_0.10': _load_condition_scores(output / 'scores' / 'v3_masked_teacher_pref512_l35_0.1'),
        'masked_late4_0.03': _load_condition_scores(output / 'scores' / 'v3_masked_teacher_late4_pref512_0.03'),
    }

    eval_specs = [
        # Reference Baselines
        ('Vanilla OPD (T - S)', 'vanilla', 'student', None),
        ('Pure SV L35 Pref512 a=0.03 (T+v - S)', 'pref512_l35_0.03', 'student', None),
        ('Pure SV L35 Pref512 a=0.05 (T+v - S)', 'pref512_l35_0.05', 'student', None),
        ('CompassOPD (T - Ref0.8B)', 'vanilla', 'ref', None),
        # Scheme 1: Dynamic Steer-CompassOPD
        ('S1 Steer-Compass L35 a=0.03', 'pref512_l35_0.03', 'ref', None),
        ('S1 Steer-Compass L35 a=0.05', 'pref512_l35_0.05', 'ref', None),
        ('S1 Steer-Compass L35 a=0.10', 'pref512_l35_0.10', 'ref', None),
        ('S1 Steer-Compass Late4 a=0.03', 'pref512_late4_0.03', 'ref', None),
        # Scheme 2a: Self-Contrastive Asymmetric (T(+v|x) - T(0|x_masked))
        ('S2 CCE Baseline a=0 (T|x - T|xm)', 'vanilla', 'masked_teacher', 'masked_vanilla'),
        ('S2a Self-Contr Asym L35 a=0.03', 'pref512_l35_0.03', 'masked_teacher', 'masked_vanilla'),
        ('S2a Self-Contr Asym L35 a=0.05', 'pref512_l35_0.05', 'masked_teacher', 'masked_vanilla'),
        ('S2a Self-Contr Asym L35 a=0.10', 'pref512_l35_0.10', 'masked_teacher', 'masked_vanilla'),
        ('S2a Self-Contr Asym Late4 a=0.03', 'pref512_late4_0.03', 'masked_teacher', 'masked_vanilla'),
        # Scheme 2b: Self-Contrastive Symmetric (T(+v|x) - T(+v|x_masked))
        ('S2b Self-Contr Sym L35 a=0.03', 'pref512_l35_0.03', 'masked_teacher', 'masked_l35_0.03'),
        ('S2b Self-Contr Sym L35 a=0.05', 'pref512_l35_0.05', 'masked_teacher', 'masked_l35_0.05'),
        ('S2b Self-Contr Sym L35 a=0.10', 'pref512_l35_0.10', 'masked_teacher', 'masked_l35_0.10'),
        ('S2b Self-Contr Sym Late4 a=0.03', 'pref512_late4_0.03', 'masked_teacher', 'masked_late4_0.03'),
    ]

    results = []
    hdr = f"{'Scheme / Condition':38s} | {'ESC':6s} | {'ALL_RA':8s} | {'ALL_sQ':8s} | {'EOS_RA':8s} | {'EOS_sQ':8s} | {'Comp_r':6s} | {'A>0%':5s} | {'AdvStd':6s}"
    print('\n' + hdr)
    print('-' * len(hdr))
    for label, t_key, b_mode, b_key in eval_specs:
        r = _evaluate_formula(label, pre, trajectories, cache[t_key], b_mode, cache[b_key] if b_key else None)
        results.append(r)
        print(
            f"{label:38s} | {r['esc']:6.4f} | {r['all_ra']:+8.4f} | {r['all_sq']:+8.4f} | "
            f"{r['eos_ra']:+8.4f} | {r['eos_sq']:+8.4f} | {r['compass_r']:6.4f} | "
            f"{100 * r['adv_pos_frac']:4.1f}% | {r['adv_std']:6.3f}"
        )

    out_path = output / 'offline_report' / 'v3_two_schemes_offline.json'
    atomic_json(out_path, {
        'masked_question': MASKED_QUESTION,
        'trajectories': len(pre),
        'results': results,
    })
    print(f'\nSaved unified two-scheme offline report -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
