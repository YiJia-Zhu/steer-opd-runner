#!/usr/bin/env python3
"""Offline Layer x Alpha frontier sweep (L23/25/27/29/31/33) with clean D_probe64_paired Slerp."""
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
from steer_opd.p0_diagnostics import native_logprob_means
from steer_opd.p0_reference import CONTEXT, TEACHER, TOKENIZER, pool_answers
from steer_opd.p0_report import advantage_rows
from steer_opd.p0_s0_v2 import OUTPUT as S0_V2_OUTPUT, _h16_entropy, _load_condition_scores
from steer_opd.p0_scoring import load_scores
from steer_opd.p0_screen import OUTPUT as BASE_S0_OUTPUT, committed_file, load_codec
from steer_opd.resumable_core import ROOT, atomic_json, atomic_torch, digest, read_json
from steer_opd.stage_contracts import codec_key
from steer_opd.training.p0_protocol import SEED
from steer_opd.training.sleep_engine import create_sleep_engine


SWEEP_LAYERS = (23, 25, 27, 29, 31, 33)
CANDIDATES = [
    (29, 0.08), (29, 0.10), (29, 0.15),
    (23, 0.05), (23, 0.10),
    (25, 0.05), (25, 0.10),
    (27, 0.05), (27, 0.10),
    (31, 0.05), (31, 0.10),
    (33, 0.05), (33, 0.10),
]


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
    probe_path = committed_file(output / 'probe64', 'probe_set.json')
    bank_path = committed_file(output / 'directions', 'directions.pt')
    mode = read_json(committed_file(base_s0 / 'gradients', 'cosine.json'))['alignment']
    rolls_audit = [r for r in read_json(committed_file(base_s0 / 'graded', 'rollouts.json'))[512:] if not r['repeated_without_eos']]

    trajectories = torch.load(trajectory_path, weights_only=True, map_location='cpu')
    bank_existing = torch.load(bank_path, weights_only=True, map_location='cpu')
    native_rows = [row['native']['teacher'] for row in trajectories]
    teacher_id = checkpoint_content_id(ROOT / TEACHER)
    codec = load_codec(TOKENIZER)
    codec_id = codec_key(codec)
    hidden_size = read_json(ROOT / TEACHER / 'config.json')['text_config']['hidden_size']

    # Step 1: Capture clean D_probe64_paired pools on SWEEP_LAYERS (cached in v3_layer_pools)
    pool_stage = StageCheckpoint(
        output / 'pools' / 'v3_layer_frontier',
        digest({'schema': 'v3_layer_pools_v1', 'probe': file_sha256(probe_path),
                'teacher': teacher_id, 'codec': codec_id, 'layers': list(SWEEP_LAYERS), 'context': CONTEXT}),
    )
    engine = None
    if pool_stage.load():
        pools_data = torch.load(pool_stage.output / 'pools.pt', map_location='cpu', weights_only=True)
    else:
        probe_items = read_json(probe_path)['items']
        question_map = {item['id']: item['question'] for item in probe_items}
        t_rows = [{'id': item['id'], 'text': item['teacher_text']} for item in probe_items]
        s_rows = [{'id': item['id'], 'text': item['student_text']} for item in probe_items]
        engine = create_sleep_engine(ROOT / TEACHER, codec.support_size, max_model_len=CONTEXT,
                                     tensor_parallel_size=1, memory=0.90, enforce_eager=True, disable_autotune=True)
        t_pools, s_pools = {}, {}
        for start in range(0, len(t_rows), 32):
            tc = t_rows[start:start + 32]; sc = s_rows[start:start + 32]
            for r, v in zip(tc, pool_answers(engine, codec, question_map, tc, hidden_size=hidden_size, layers=SWEEP_LAYERS), strict=True):
                t_pools[r['id']] = v
            for r, v in zip(sc, pool_answers(engine, codec, question_map, sc, hidden_size=hidden_size, layers=SWEEP_LAYERS), strict=True):
                s_pools[r['id']] = v
        pools_data = {'teacher': t_pools, 'student': s_pools}
        atomic_torch(pool_stage.output / 'pools.pt', pools_data)
        pool_stage.commit([pool_stage.output / 'pools.pt'], layers=list(SWEEP_LAYERS), count=len(t_pools))
        print(f'Captured probe64 pools for layers {SWEEP_LAYERS}', flush=True)

    # Compute clean unit directions + geometry
    directions = {}
    dir_stats = {}
    probe_ids = [item['id'] for item in read_json(probe_path)['items']]
    for layer in SWEEP_LAYERS:
        diffs = []
        for qid in probe_ids:
            tp = pools_data['teacher'].get(qid); sp = pools_data['student'].get(qid)
            if tp is not None and sp is not None:
                lk = layer if layer in sp else str(layer)
                diffs.append(sp[lk].float() - tp[lk].float())
        mean_d = torch.stack(diffs).mean(0)
        norm_d = float(mean_d.norm())
        unit_d = mean_d / norm_d
        directions[layer] = unit_d
        # LOO cosine
        total = torch.stack(diffs).sum(0)
        loo = [float(torch.nn.functional.cosine_similarity(d.unsqueeze(0), (total - d).unsqueeze(0)).item()) for d in diffs]
        dir_stats[str(layer)] = {'norm': norm_d, 'loo_cos_mean': float(np.mean(loo)), 'count': len(diffs)}
    cos29 = float(torch.nn.functional.cosine_similarity(
        directions[29].unsqueeze(0), bank_existing['29']['style']['D_probe64_paired'].float().unsqueeze(0)).item())
    print(f'L29 direction consistency with s0_v2 bank: cosine={cos29:.6f}', flush=True)
    for l_str, st in dir_stats.items():
        print(f'  L{l_str}: norm={st["norm"]:.3f}, LOO_cos={st["loo_cos_mean"]:.4f} (n={st["count"]})', flush=True)

    # Step 2: Score all pending candidates via EasySteer
    base_binding = digest({
        'schema': 'v3_layer_frontier_v1',
        'trajectories': file_sha256(trajectory_path),
        'pools': file_sha256(pool_stage.output / 'pools.pt'),
        'teacher': teacher_id,
        'codec': codec_id,
        'context': CONTEXT,
    })
    cond_names = [f'D_probe64_paired_l{l}_slerp_{a:g}' for l, a in CANDIDATES]
    stages = {name: StageCheckpoint(output / 'scores' / name, digest({'base': base_binding, 'cond': name}))
              for name in cond_names}
    pending = [(name, l, a) for name, (l, a) in zip(cond_names, CANDIDATES) if not stages[name].load()]
    if pending:
        if engine is None:
            engine = create_sleep_engine(ROOT / TEACHER, codec.support_size, max_model_len=CONTEXT,
                                         tensor_parallel_size=1, memory=0.90, enforce_eager=True, disable_autotune=True)
        for idx, (name, layer, alpha) in enumerate(pending, 1):
            payload = {layer: directions[layer]}
            req_specs = [build_spec(r, [True] * len(r['token_ids']), payload, operator='slerp', alpha=alpha, mode='fixed_prefix')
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
            print(f'Frontier [{idx}/{len(pending)}] {name} done (rescored={fixed_count})', flush=True)

    # Step 3: Full unified diagnostic comparison
    student_es = _load_condition_scores(output / 'scores' / 'student_easysteer')
    van = _load_condition_scores(output / 'scores' / 'vanilla_easysteer')
    ref = load_scores(base_s0, 'reference')
    rows = [r for r in advantage_rows(trajectories, van, ref, mode) if r['index'] != 247]

    pre = []
    van_t_lps, van_advs = [], []
    for row in rows:
        i = row['index']
        units = [u for u in trajectories[i]['alignment']['units'] if u['valid']]
        s_starts = np.array([u['ranges']['student'][0] for u in units], dtype=np.int64)
        s_ends = np.array([u['ranges']['student'][1] for u in units], dtype=np.int64)
        t_starts = np.array([u['ranges']['teacher'][0] for u in units], dtype=np.int64)
        t_ends = np.array([u['ranges']['teacher'][1] for u in units], dtype=np.int64)
        sh_np = student_es[i]['h16'].float().numpy()
        s_h_spans = _fast_span_means(sh_np, s_starts, s_ends)
        v_lp = native_logprob_means(trajectories[i]['alignment'], 'teacher', van[i]['logps'])[row['mask']].float().numpy()
        s_lp = row['student'].float().numpy()
        van_t_lps.append(v_lp); van_advs.append(v_lp - s_lp)
        pre.append({
            'row': row, 'idx': i, 'normal_eos': bool(rolls_audit[i]['normal_eos']),
            't_starts': t_starts, 't_ends': t_ends, 's_h_spans': s_h_spans,
            'student_lp': s_lp, 'van_lp': v_lp, 'compass_adv': row['compass'].float().numpy(),
        })
    van_adv_cat = np.concatenate(van_advs)
    van_t_cat = np.concatenate(van_t_lps)
    m_pos05 = van_adv_cat > 0.05
    m_neg1 = van_adv_cat < -1.0

    compare = [
        'vanilla_easysteer',
        'D_probe64_paired_l23_slerp_0.05', 'D_probe64_paired_l23_slerp_0.1',
        'D_probe64_paired_l25_slerp_0.05', 'D_probe64_paired_l25_slerp_0.1',
        'D_probe64_paired_l27_slerp_0.05', 'D_probe64_paired_l27_slerp_0.1',
        'D_probe64_paired_l29_slerp_0.03', 'D_probe64_paired_l29_slerp_0.05',
        'D_probe64_paired_l29_slerp_0.08', 'D_probe64_paired_l29_slerp_0.1', 'D_probe64_paired_l29_slerp_0.15',
        'D_probe64_paired_l31_slerp_0.05', 'D_probe64_paired_l31_slerp_0.1',
        'D_probe64_paired_l33_slerp_0.05', 'D_probe64_paired_l33_slerp_0.1',
        'D_probe64_paired_l35_slerp_0.05', 'D_probe64_paired_l35_slerp_0.1',
    ]
    summary = {'direction_stats': dir_stats, 'conditions': {}}
    hdr = f"{'Condition':32s} | {'ESC':6s} | {'Comp_r':6s} | {'ALL_RA':7s} | {'EOS_sQ':7s} | {'dEOS_CW':8s} | {'H_t':6s} | {'A>0%':5s} | {'dT(>+.05)':9s} | {'dT(<-1)':8s} | {'pEOS':6s}"
    print('\n' + hdr); print('-' * len(hdr))
    for cond in compare:
        ctrl = van if cond == 'vanilla_easysteer' else _load_condition_scores(output / 'scores' / cond)
        esc_all, all_c, all_w, fc, fcomp, ftlp, fht, peos_l, ec, ew = [], [], [], [], [], [], [], [], [], []
        bqe = defaultdict(lambda: {True: [], False: []})
        for item in pre:
            i, row = item['idx'], item['row']
            th_raw = ctrl[i]['h16'].float().numpy()
            fht.append(th_raw)
            esc_all.append(_pearson_np(item['s_h_spans'], _fast_span_means(th_raw, item['t_starts'], item['t_ends'])))
            t_lp = native_logprob_means(trajectories[i]['alignment'], 'teacher', ctrl[i]['logps'])[row['mask']].float().numpy()
            cand = t_lp - item['student_lp']
            m = float(cand.mean())
            fc.append(cand); fcomp.append(item['compass_adv']); ftlp.append(t_lp)
            (all_c if row['correct'] else all_w).append(m)
            if item['normal_eos']:
                bqe[row['question_id']][row['correct']].append(m)
                peos_l.append(math.exp(float(ctrl[i]['logps'][-1])))
                dt_i = float((t_lp - item['van_lp']).mean())
                (ec if row['correct'] else ew).append(dt_i)
        cand_cat = np.concatenate(fc); dt = np.concatenate(ftlp) - van_t_cat
        rec = {
            'esc_med': float(np.median(esc_all)),
            'comp_r': _pearson_np(cand_cat, np.concatenate(fcomp)),
            'all_ra': float(np.mean(all_c) - np.mean(all_w)),
            'eos_sq': float(np.mean([np.mean(d[True]) - np.mean(d[False]) for d in bqe.values() if d[True] and d[False]])),
            'diff_eos_cw': float(np.mean(ec) - np.mean(ew)),
            'h_t': float(np.mean(np.concatenate(fht))),
            'frac_pos': float(np.mean(cand_cat > 0)) * 100.0,
            'dt_pos05': float(np.mean(dt[m_pos05])),
            'dt_neg1': float(np.mean(dt[m_neg1])),
            'peos': float(np.mean(peos_l)),
        }
        summary['conditions'][cond] = rec
        print(f"{cond:32s} | {rec['esc_med']:6.4f} | {rec['comp_r']:6.4f} | {rec['all_ra']:+7.4f} | {rec['eos_sq']:+7.4f} | {rec['diff_eos_cw']:+8.5f} | {rec['h_t']:6.4f} | {rec['frac_pos']:5.2f} | {rec['dt_pos05']:+9.5f} | {rec['dt_neg1']:+8.5f} | {rec['peos']:6.4f}", flush=True)

    out_path = output / 'offline_report' / 'v3_layer_frontier.json'
    atomic_json(out_path, summary)
    print(f'Saved {out_path}', flush=True)


if __name__ == '__main__':
    main()
