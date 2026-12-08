#!/usr/bin/env python3
"""Offline test of Hypothesis A (Multi-Layer Gentle Steering) & Hypothesis B (Length-Matched Prefix SV)."""
import math
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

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


CAPTURE_LAYERS = (31, 33, 35, 36, 37, 38, 39)
PREFIX_CAP = 512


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


def capture_full_and_prefix(engine, tokenizer, probe_items, layers, hidden_size):
    """Capture both full-body and length-matched prefix (min(len_S, len_T, 512)) means in one pass."""
    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    # Pre-encode paired student & teacher texts to know matched prefix K = min(len_S, len_T, PREFIX_CAP)
    pairs = []
    for item in probe_items:
        p = prompt_text(tokenizer, item['question'], enable_thinking=False)
        enc_s = encode_answer(tokenizer, p, item['student_text'], CONTEXT - 1)
        enc_t = encode_answer(tokenizer, p, item['teacher_text'], CONTEXT - 1)
        if enc_s['response_ids'] and enc_t['response_ids']:
            k_match = min(len(enc_s['response_ids']), len(enc_t['response_ids']), PREFIX_CAP)
            pairs.append((item['id'], enc_s, enc_t, k_match))

    full_s, full_t = {l: {} for l in layers}, {l: {} for l in layers}
    pref_s, pref_t = {l: {} for l in layers}, {l: {} for l in layers}

    def run_role(role_idx, full_dst, pref_dst):
        scheduler = engine.llm_engine.vllm_config.scheduler_config
        for start in range(0, len(pairs), 32):
            chunk = pairs[start:start + 32]
            work = []
            for qid, enc_s, enc_t, k_match in chunk:
                enc = enc_s if role_idx == 0 else enc_t
                tokens = enc['input_ids']
                positions = list(range(len(enc['prompt_ids']), len(tokens)))
                work.append((qid, tokens, positions, k_match))
            budgets = capture_budgets(sum(len(pos) for _, _, pos, _ in work),
                                      hidden_size, len(layers), scheduler.max_num_batched_tokens)
            res = capture(engine, [{'prompt_token_ids': tok} for _, tok, _, _ in work],
                          max_tokens=1, layers=list(layers), dtype='bfloat16', steering=False, seed=42,
                          repetition_detection=vllm_repetition_detection(),
                          per_prompt_selects=[SelectSpec(prompt_positions=pos) for _, _, pos, _ in work],
                          **budgets)
            for idx, (qid, tok, pos, k_match) in enumerate(work):
                sample = res.sample(idx)
                for l in layers:
                    st = sample[l].detach().cpu().float()
                    full_dst[l][qid] = st.mean(0)
                    pref_dst[l][qid] = st[:k_match].mean(0)

    run_role(0, full_s, pref_s)
    run_role(1, full_t, pref_t)
    return {'full_s': full_s, 'full_t': full_t, 'pref_s': pref_s, 'pref_t': pref_t,
            'qids': [p[0] for p in pairs]}


def main():
    configure_seed(SEED)
    output = ROOT / S0_V2_OUTPUT
    base_s0 = ROOT / BASE_S0_OUTPUT

    trajectory_path = committed_file(base_s0 / 'alignment', 'trajectories.pt')
    probe_path = committed_file(output / 'probe64', 'probe_set.json')
    mode = read_json(committed_file(base_s0 / 'gradients', 'cosine.json'))['alignment']
    rolls_audit = [r for r in read_json(committed_file(base_s0 / 'graded', 'rollouts.json'))[512:] if not r['repeated_without_eos']]

    trajectories = torch.load(trajectory_path, weights_only=True, map_location='cpu')
    native_rows = [row['native']['teacher'] for row in trajectories]
    teacher_id = checkpoint_content_id(ROOT / TEACHER)
    codec = load_codec(TOKENIZER)
    codec_id = codec_key(codec)
    hidden_size = read_json(ROOT / TEACHER / 'config.json')['text_config']['hidden_size']

    pool_stage = StageCheckpoint(
        output / 'pools' / 'v3_late_and_prefix512',
        digest({'schema': 'v3_late_and_prefix512_v1', 'probe': file_sha256(probe_path),
                'teacher': teacher_id, 'codec': codec_id, 'layers': list(CAPTURE_LAYERS), 'cap': PREFIX_CAP}),
    )
    engine = None
    if pool_stage.load():
        pdata = torch.load(pool_stage.output / 'pools.pt', map_location='cpu', weights_only=True)
    else:
        probe_items = read_json(probe_path)['items']
        engine = create_sleep_engine(ROOT / TEACHER, codec.support_size, max_model_len=CONTEXT,
                                     tensor_parallel_size=1, memory=0.90, enforce_eager=True, disable_autotune=True)
        pdata = capture_full_and_prefix(engine, codec.tokenizer, probe_items, CAPTURE_LAYERS, hidden_size)
        atomic_torch(pool_stage.output / 'pools.pt', pdata)
        pool_stage.commit([pool_stage.output / 'pools.pt'], layers=list(CAPTURE_LAYERS), count=len(pdata['qids']))
        print(f'Captured full + prefix512 pools for {CAPTURE_LAYERS}', flush=True)

    # Compute unit directions and compare full vs prefix512
    full_dirs, pref_dirs, geom = {}, {}, {}
    qids = pdata['qids']
    for l in CAPTURE_LAYERS:
        df = torch.stack([pdata['full_s'][l][q] - pdata['full_t'][l][q] for q in qids]).mean(0)
        dp = torch.stack([pdata['pref_s'][l][q] - pdata['pref_t'][l][q] for q in qids]).mean(0)
        full_dirs[l] = df / df.norm()
        pref_dirs[l] = dp / dp.norm()
        cos_fp = float(torch.nn.functional.cosine_similarity(full_dirs[l].unsqueeze(0), pref_dirs[l].unsqueeze(0)).item())
        geom[str(l)] = {'full_norm': float(df.norm()), 'pref_norm': float(dp.norm()), 'cos_full_vs_pref512': cos_fp}
        print(f'  L{l}: full_norm={df.norm():.3f}, pref512_norm={dp.norm():.3f}, cos(full, pref512)={cos_fp:.4f}', flush=True)

    # Candidate list: (name, layers, source_dict, operator, alpha)
    candidates = [
        ('v3_pref512_l35_slerp_0.05', (35,), pref_dirs, 'slerp', 0.05),
        ('v3_pref512_l35_slerp_0.1', (35,), pref_dirs, 'slerp', 0.10),
        ('v3_pref512_l33_slerp_0.05', (33,), pref_dirs, 'slerp', 0.05),
        ('v3_late4_full_slerp_0.02', (35, 36, 37, 38), full_dirs, 'slerp', 0.02),
        ('v3_late4_full_slerp_0.03', (35, 36, 37, 38), full_dirs, 'slerp', 0.03),
        ('v3_late4_full_slerp_0.04', (35, 36, 37, 38), full_dirs, 'slerp', 0.04),
        ('v3_late5_full_slerp_0.02', (35, 36, 37, 38, 39), full_dirs, 'slerp', 0.02),
        ('v3_late5_full_slerp_0.03', (35, 36, 37, 38, 39), full_dirs, 'slerp', 0.03),
        ('v3_fullattn3_full_slerp_0.03', (31, 35, 39), full_dirs, 'slerp', 0.03),
        ('v3_fullattn3_full_slerp_0.05', (31, 35, 39), full_dirs, 'slerp', 0.05),
        ('v3_late4_pref512_slerp_0.03', (35, 36, 37, 38), pref_dirs, 'slerp', 0.03),
        ('v3_late4_pref512_slerp_0.05', (35, 36, 37, 38), pref_dirs, 'slerp', 0.05),
        ('v3_late4_full_normadd_0.03', (35, 36, 37, 38), full_dirs, 'norm_add', 0.03),
    ]

    base_binding = digest({
        'schema': 'v3_multilayer_prefix_v1',
        'trajectories': file_sha256(trajectory_path),
        'pools': file_sha256(pool_stage.output / 'pools.pt'),
        'teacher': teacher_id,
        'codec': codec_id,
        'context': CONTEXT,
    })
    stages = {c[0]: StageCheckpoint(output / 'scores' / c[0], digest({'base': base_binding, 'cond': c[0]})) for c in candidates}
    pending = [c for c in candidates if not stages[c[0]].load()]
    if pending:
        if engine is None:
            engine = create_sleep_engine(ROOT / TEACHER, codec.support_size, max_model_len=CONTEXT,
                                         tensor_parallel_size=1, memory=0.90, enforce_eager=True, disable_autotune=True)
        for idx, (name, layers, sdict, op, alpha) in enumerate(pending, 1):
            payload = {l: sdict[l] for l in layers}
            req_specs = [build_spec(r, [True] * len(r['token_ids']), payload, operator=op, alpha=alpha, mode='fixed_prefix')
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
            print(f'MultiLayer/Pref [{idx}/{len(pending)}] {name} done (rescored={fixed_count})', flush=True)

    # Full unified evaluation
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
        'D_probe64_paired_l35_slerp_0.05',
        'D_probe64_paired_l35_slerp_0.1',
        'D_probe64_paired_l33_slerp_0.05',
        *[c[0] for c in candidates],
    ]
    summary = {'geometry': geom, 'conditions': {}}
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

    out_path = output / 'offline_report' / 'v3_multilayer_prefix.json'
    atomic_json(out_path, summary)
    print(f'Saved {out_path}', flush=True)


if __name__ == '__main__':
    main()
