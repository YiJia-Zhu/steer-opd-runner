#!/usr/bin/env python3
"""Compare Smooth-Deficit L35 Slerp, L35+L39 Slerp, and v_ground (prompt-masked SV) on S0-v2."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.direction_bank import file_sha256
from steer_opd.easysteer_extraction import capture_budgets
from steer_opd.easysteer_static import build_spec, fixed_prefix_scores
from steer_opd.experiment_runtime import StageCheckpoint, configure_seed
from steer_opd.extraction import encode_answer
from steer_opd.generation_policy import vllm_repetition_detection
from steer_opd.math_data import prompt_text
from steer_opd.p0_diagnostics import native_logprob_means, style_geometry
from steer_opd.p0_reference import CONTEXT, TEACHER, TOKENIZER, pool_answers
from steer_opd.p0_report import advantage_rows
from steer_opd.p0_s0_v2 import (
    OUTPUT as S0_V2_OUTPUT,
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


def _capture_l35_pools(engine, tokenizer, prompts, answers, *, hidden_size):
    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    work = []
    for p, a in zip(prompts, answers, strict=True):
        enc = encode_answer(tokenizer, p, a, CONTEXT - 1)
        tokens = enc['input_ids']
        positions = list(range(len(enc['prompt_ids']), len(tokens)))
        assert positions, 'Empty response encoding'
        work.append((tokens, positions))
    sched = engine.llm_engine.vllm_config.scheduler_config
    budgets = capture_budgets(sum(len(pos) for _, pos in work), hidden_size, 1, sched.max_num_batched_tokens)
    res = capture(
        engine,
        [{'prompt_token_ids': tok} for tok, _ in work],
        max_tokens=1,
        layers=[35],
        dtype='bfloat16',
        steering=False,
        seed=SEED,
        repetition_detection=vllm_repetition_detection(),
        per_prompt_selects=[SelectSpec(prompt_positions=pos) for _, pos in work],
        **budgets,
    )
    pools = []
    for i in range(len(work)):
        # result tensor for single layer 35: [num_positions, H]
        h = res.sample_activations(i, 35) if hasattr(res, 'sample_activations') else res.activations[i][35]
        pools.append(h.float().mean(0).cpu())
    return pools


def main():
    configure_seed(SEED)
    output = ROOT / S0_V2_OUTPUT
    base_s0 = ROOT / BASE_S0_OUTPUT

    trajectory_path = committed_file(base_s0 / 'alignment', 'trajectories.pt')
    bank_path = committed_file(output / 'directions', 'directions.pt')
    geometry_path = committed_file(output / 'directions', 'geometry.json')
    gradient_path = committed_file(base_s0 / 'gradients', 'cosine.json')
    rollouts_path = committed_file(base_s0 / 'graded', 'rollouts.json')
    probe_path = committed_file(output / 'probe64', 'probe_set.json')
    teacher_pools_path = committed_file(output / 'pools/teacher_probe', 'pools.pt')

    trajectories = torch.load(trajectory_path, weights_only=True, map_location='cpu')
    bank = torch.load(bank_path, weights_only=True, map_location='cpu')
    geometry = read_json(geometry_path)
    mode = read_json(gradient_path)['alignment']
    rolls_audit = [r for r in read_json(rollouts_path)[512:] if not r['repeated_without_eos']]
    probe_set = read_json(probe_path)
    teacher_probe_pools = torch.load(teacher_pools_path, weights_only=True, map_location='cpu')

    native_rows = [row['native']['teacher'] for row in trajectories]
    teacher_id = checkpoint_content_id(ROOT / TEACHER)
    codec = load_codec(TOKENIZER)
    codec_id = codec_key(codec)
    cfg = read_json(ROOT / TEACHER / 'config.json')
    hidden_size = cfg.get('text_config', cfg)['hidden_size']

    mu_t35 = bank['35']['reference_centroid'][VARIANT].float()
    v35 = bank['35']['style'][VARIANT].float()
    norm_d35 = float(geometry['35']['style'][VARIANT]['mean_displacement_norm'])
    # Smooth deficit target: h1 = mu_T, h2 = mu_T + 2*N0*v (= mu_S + N0*v) -> g_t = 0.5 at mu_S, 1.0 at mu_T, 0 at overshoot
    mu_s35_2x = mu_t35 + 2.0 * norm_d35 * v35
    v39 = bank['39']['style'][VARIANT].float()

    base_binding = digest({
        'schema': 'v3_sv_candidates_v1',
        'trajectories': file_sha256(trajectory_path),
        'bank': file_sha256(bank_path),
        'teacher': teacher_id,
        'codec': codec_id,
        'context': CONTEXT,
    })

    # Load teacher reference texts for probe64
    teacher_refs = {r['id']: r['text'] for r in read_json(ROOT / 'outputs/step_1_rollout/teacher/teacher_rollouts.json')}
    engine = create_sleep_engine(
        ROOT / TEACHER,
        codec.support_size,
        max_model_len=CONTEXT,
        tensor_parallel_size=1,
        memory=0.90,
        enforce_eager=True,
        disable_autotune=True,
    )
    probe_ids = probe_set['probe_ids']
    t_full_pools = [teacher_probe_pools[qid]['35'].float() for qid in probe_ids]
    masked_qmap = {qid: 'Solve the following math problem.' for qid in probe_ids}
    masked_rows = [{'id': qid, 'text': teacher_refs[qid]} for qid in probe_ids]
    t_masked_raw = pool_answers(engine, codec, masked_qmap, masked_rows, hidden_size=hidden_size, layers=(35,))
    t_masked_pools = [vecs['35'].float() for vecs in t_masked_raw]

    v_ground_raw, ground_geom = style_geometry(t_full_pools, t_masked_pools)
    cos_gv = float(torch.dot(v_ground_raw, v35))
    v_ground_orth = v_ground_raw - cos_gv * v35
    v_ground_orth = v_ground_orth / v_ground_orth.norm().clamp_min(1e-8)
    print(f'\n=== v_ground (Full Prompt - Masked Prompt on 64 Probe Questions, L35) ===')
    print(f'  d_prime={ground_geom["d_prime"]:.3f}, LOO_cos_mean={ground_geom["leave_one_out_cosine_mean"]:.4f}, '
          f'frac_pos={ground_geom["fraction_positive_cosine"]:.3f}, norm={ground_geom["mean_displacement_norm"]:.3f}, '
          f'cos(v_ground, v_style)={cos_gv:+.4f}', flush=True)

    # Combine v_style + lambda * v_ground_orth (unit normalized)
    v_dual_02 = v35 + 0.25 * v_ground_orth
    v_dual_02 = v_dual_02 / v_dual_02.norm()
    v_dual_05 = v35 + 0.50 * v_ground_orth
    v_dual_05 = v_dual_05 / v_dual_05.norm()

    candidates = [
        ('v3_smooth_deficit_l35_0.3', 'deficit_slerp', {35: (mu_t35, mu_s35_2x)}, 0.30),
        ('v3_smooth_deficit_l35_0.4', 'deficit_slerp', {35: (mu_t35, mu_s35_2x)}, 0.40),
        ('v3_l35_l39_slerp_0.15', 'slerp', {35: v35, 39: v39}, 0.15),
        ('v3_dual_style_ground025_l35_0.2', 'slerp', {35: v_dual_02}, 0.20),
        ('v3_dual_style_ground050_l35_0.2', 'slerp', {35: v_dual_05}, 0.20),
    ]

    for idx, (name, op, payload, alpha) in enumerate(candidates, 1):
        stage = StageCheckpoint(output / 'scores' / name, digest({'base': base_binding, 'cond': name}))
        if stage.load():
            print(f'Candidate [{idx}/{len(candidates)}] {name} cached', flush=True)
            continue
        req_specs = [
            build_spec(r, [True] * len(r['token_ids']), payload, operator=op, alpha=alpha, mode='fixed_prefix')
            for r in native_rows
        ]
        scored = fixed_prefix_scores(engine, native_rows, req_specs, k=16, include_sampled=True)
        fixed_count = 0
        for i, item in enumerate(scored):
            t_mean = float(item['sampled_logps'].float().mean())
            s_mean = float(np.mean(trajectories[i]['student_raw']))
            if t_mean < -5.0 and s_mean > -1.0:
                scored[i] = fixed_prefix_scores(engine, [native_rows[i]], [req_specs[i]], k=16, include_sampled=True)[0]
                fixed_count += 1
        packed = [{'logps': item['sampled_logps'], 'h16': _h16_entropy(item['logps'])} for item in scored]
        path = stage.output / 'scores.pt'
        atomic_torch(path, packed)
        stage.commit([path], trajectories=len(packed), model_content_id=teacher_id, gdn_glitches_rescored=fixed_count)
        print(f'Candidate [{idx}/{len(candidates)}] {name} done (rescored={fixed_count})', flush=True)

    # Vectorized summary table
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

    all_conds = [
        'vanilla_easysteer',
        'D_probe64_paired_l35_slerp_0.15',
        'D_probe64_paired_l35_slerp_0.2',
        'D_probe64_paired_l35_deficit_slerp_0.4',
        *[name for name, _, _, _ in candidates],
    ]

    summary = {'v_ground_geometry': {**ground_geom, 'cos_with_v_style': cos_gv}, 'conditions': {}}
    print('\n=== V3 Pure-SV Candidates Comparison (ESC + RA-Margin + Compass_r) ===')
    hdr = (
        f'{"Condition":38s} | {"ESC_med":>7s} {"ESC_avg":>7s} {"ESC_1:1":>7s} '
        f'| {"ALL_RA":>7s} {"ALL_sQ":>7s} | {"EOS_RA":>7s} {"EOS_sQ":>7s} | {"Comp_r":>6s}'
    )
    print(hdr)
    print('-' * len(hdr))
    for cond in all_conds:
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
            flat_cand.append(cand); flat_comp.append(item['compass_adv'])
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
            'all479_ra_all': all_ra, 'all479_ra_sameq': all_sq, 'all479_posq': f'{all_pos}/{all_nq}',
            'eos337_ra_all': eos_ra, 'eos337_ra_sameq': eos_sq, 'eos337_posq': f'{eos_pos}/{eos_nq}',
            'compass_pearson': comp_r,
        }
        summary['conditions'][cond] = rec
        print(
            f'{cond:38s} | {rec["esc_st_median"]:7.4f} {rec["esc_st_mean"]:7.4f} {rec["esc_st_strict_median"]:7.4f} '
            f'| {all_ra:+7.4f} {all_sq:+7.4f} | {eos_ra:+7.4f} {eos_sq:+7.4f} | {comp_r:6.4f}',
            flush=True,
        )

    out_path = output / 'offline_report' / 'v3_sv_candidates.json'
    atomic_json(out_path, summary)
    print(f'\nSaved V3 SV candidates summary to {out_path}', flush=True)


if __name__ == '__main__':
    main()
