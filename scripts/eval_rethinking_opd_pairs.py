#!/usr/bin/env python3
"""Benchmark offline OPD diagnostic metrics on Rethinking-OPD verified pairs:
  - Student:            DeepSeek-R1-Distill-Qwen-1.5B
  - Successful Teacher: JustRL-DeepSeek-1.5B          (same-family RL teacher -> OPD succeeds)
  - Failed Teacher:     DeepSeek-R1-Distill-Qwen-7B   (same-pipeline 7B teacher -> OPD fails)

Uses the exact same 128 held-out OpenThoughts-3-Math audit questions as our Qwen3 S0-v2 audit,
computes ESC, V4 80/20 entropy-bucket breakdown, Rethinking OPD metrics (Overlap Ratio,
Overlap Mass, Overlap-Token Advantage, Entropy Gap, RA-Margin, AUROC, Depth profile, Anisotropy),
and CompassOPD metrics (Sign Agreement, Pearson corr, |A_t| concentration on High-H_S vs Low-H_S),
then compares directly against cached Qwen3-4B <- Qwen3.5-35B-A3B results on CPU.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import torch

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.direction_bank import file_sha256
from steer_opd.easysteer_static import fixed_prefix_scores
from steer_opd.experiment_runtime import StageCheckpoint, configure_seed
from steer_opd.generation_policy import vllm_repetition_detection
from steer_opd.math_data import prompt_ids
from steer_opd.p0_diagnostics import auc, native_logprob_means, same_question_auc
from steer_opd.p0_report import advantage_rows
from steer_opd.p0_s0_v2 import OUTPUT as S0_V2_OUTPUT, _h16_entropy, _load_condition_scores
from steer_opd.p0_scoring import load_scores
from steer_opd.p0_screen import OUTPUT as BASE_S0_OUTPUT, SEEDS, committed_file, load_codec, question_split
from steer_opd.resumable_core import ROOT, atomic_json, atomic_torch, digest, read_json
from steer_opd.stage_contracts import codec_key
from steer_opd.training.p0_protocol import SEED, rollout_health
from steer_opd.training.sleep_engine import create_sleep_engine


OUT_ROOT = ROOT / 'outputs/step_6_summary/rethinking_opd_pairs'
MODELS = {
    'student_1.5b': 'assets/models/DeepSeek-R1-Distill-Qwen-1.5B',
    'justrl_1.5b': 'assets/models/JustRL-DeepSeek-1.5B',
    'r1_distill_7b': 'assets/models/DeepSeek-R1-Distill-Qwen-7B',
}
MAX_NEW_TOKENS = 8192
MAX_MODEL_LEN = 12288
TOP_K = 16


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


def rollout_stage_obj(audit_questions):
    student_id = checkpoint_content_id(ROOT / MODELS['student_1.5b'])
    key = digest({
        'schema': 'rethinking_opd_pairs_rollout_v1',
        'student': student_id,
        'question_ids': [q['id'] for q in audit_questions],
        'seeds': SEEDS,
        'max_new_tokens': MAX_NEW_TOKENS,
        'temp': 0.7,
        'top_p': 0.95,
    })
    return StageCheckpoint(OUT_ROOT / 'rollouts', key), student_id


def score_stage_obj(role, rollout_path):
    model_id = checkpoint_content_id(ROOT / MODELS[role])
    key = digest({
        'schema': 'rethinking_opd_pairs_score_v1',
        'role': role,
        'model': model_id,
        'rollouts': file_sha256(rollout_path),
        'top_k': TOP_K,
    })
    return StageCheckpoint(OUT_ROOT / 'scores' / role, key), model_id


def run_rollout_and_student_score():
    from vllm import SamplingParams

    configure_seed(SEED)
    _, audit_questions = question_split()
    r_stage, student_id = rollout_stage_obj(audit_questions)
    codec = load_codec(MODELS['student_1.5b'])
    engine = None

    if not r_stage.load():
        t0 = time.monotonic()
        engine = create_sleep_engine(
            ROOT / MODELS['student_1.5b'], codec.support_size,
            max_model_len=MAX_MODEL_LEN, tensor_parallel_size=1,
            memory=0.75, enforce_eager=True, disable_autotune=True,
        )
        prompts = []
        owners = []
        for q in audit_questions:
            pids = prompt_ids(codec.tokenizer, q['question'])
            for seed in SEEDS:
                prompts.append({'prompt_token_ids': pids})
                owners.append((q, seed, pids))
        params = [
            SamplingParams(
                temperature=0.7, top_p=0.95, n=1, seed=seed,
                max_tokens=MAX_NEW_TOKENS,
                stop_token_ids=sorted(codec.eos),
                repetition_detection=vllm_repetition_detection(),
            )
            for _, seed, _ in owners
        ]
        outputs = engine.generate(prompts, params, steering=[False] * len(prompts), use_tqdm=True)
        rows = []
        for idx, ((q, seed, pids), out) in enumerate(zip(owners, outputs, strict=True)):
            res = out.outputs[0]
            toks = list(res.token_ids)
            sampled_stop = toks[-1] if toks and res.finish_reason == 'stop' else None
            health = rollout_health(toks, codec.eos, sampled_stop_id=sampled_stop, stop_reason=res.stop_reason)
            rows.append({
                'index': idx,
                'question_id': q['id'],
                'seed': seed,
                'question': q['question'],
                'gold': q['gold'],
                'prompt_token_ids': pids,
                'token_ids': toks,
                'text': res.text,
                'token_count': len(toks),
                'finish_reason': res.finish_reason,
                'stop_reason': res.stop_reason,
                **health,
            })
        resp_path = r_stage.output / 'rollouts.json'
        atomic_json(resp_path, rows)
        correct = grade_with_opd_venv(resp_path)
        elapsed = time.monotonic() - t0
        r_stage.commit([resp_path], trajectories=len(rows), correct=correct, elapsed_sec=round(elapsed, 1),
                       student_content_id=student_id)
        print(f'[Rollout] Done {len(rows)} trajs, correct={correct}/{len(rows)} ({100*correct/len(rows):.1f}%), {elapsed:.1f}s', flush=True)

    rollout_path = r_stage.output / 'rollouts.json'
    s_stage, _ = score_stage_obj('student_1.5b', rollout_path)
    if not s_stage.load():
        rows = read_json(rollout_path)
        score_rows = [{'id': f'r{r["index"]}', 'prompt_token_ids': r['prompt_token_ids'], 'token_ids': r['token_ids']}
                      for r in rows]
        if engine is None:
            engine = create_sleep_engine(
                ROOT / MODELS['student_1.5b'], codec.support_size,
                max_model_len=MAX_MODEL_LEN, tensor_parallel_size=1,
                memory=0.75, enforce_eager=True, disable_autotune=True,
            )
        t0 = time.monotonic()
        scored = fixed_prefix_scores(engine, score_rows, [False] * len(score_rows), k=TOP_K, include_sampled=True)
        packed = [
            {
                'sampled_logps': item['sampled_logps'].float(),
                'top_ids': item['ids'].to(torch.int32),
                'top_logps': item['logps'].to(torch.float16),
                'h16': _h16_entropy(item['logps']).float(),
            }
            for item in scored
        ]
        out_path = s_stage.output / 'scores.pt'
        atomic_torch(out_path, packed)
        elapsed = time.monotonic() - t0
        s_stage.commit([out_path], trajectories=len(packed), elapsed_sec=round(elapsed, 1),
                       model_content_id=student_id)
        print(f'[Score student_1.5b] Done {len(packed)} trajs in {elapsed:.1f}s', flush=True)


def run_score_role(role):
    configure_seed(SEED)
    _, audit_questions = question_split()
    r_stage, _ = rollout_stage_obj(audit_questions)
    assert r_stage.load(), 'Rollouts must be generated first'
    rollout_path = r_stage.output / 'rollouts.json'
    s_stage, model_id = score_stage_obj(role, rollout_path)
    if s_stage.load():
        print(f'[Score {role}] Already cached, skipping.', flush=True)
        return

    rows = read_json(rollout_path)
    score_rows = [{'id': f'r{r["index"]}', 'prompt_token_ids': r['prompt_token_ids'], 'token_ids': r['token_ids']}
                  for r in rows]
    codec = load_codec(MODELS[role])
    t0 = time.monotonic()
    engine = create_sleep_engine(
        ROOT / MODELS[role], codec.support_size,
        max_model_len=MAX_MODEL_LEN, tensor_parallel_size=1,
        memory=0.75, enforce_eager=True, disable_autotune=True,
    )
    scored = fixed_prefix_scores(engine, score_rows, [False] * len(score_rows), k=TOP_K, include_sampled=True)
    packed = [
        {
            'sampled_logps': item['sampled_logps'].float(),
            'top_ids': item['ids'].to(torch.int32),
            'top_logps': item['logps'].to(torch.float16),
            'h16': _h16_entropy(item['logps']).float(),
        }
        for item in scored
    ]
    out_path = s_stage.output / 'scores.pt'
    atomic_torch(out_path, packed)
    elapsed = time.monotonic() - t0
    s_stage.commit([out_path], trajectories=len(packed), elapsed_sec=round(elapsed, 1), model_content_id=model_id)
    print(f'[Score {role}] Done {len(packed)} trajs in {elapsed:.1f}s', flush=True)


def _pearson_np(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 2:
        return float('nan')
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 1e-12 else float('nan')


def _overlap_stats_seq(s_ids, s_lp, t_ids, t_lp, k):
    """Vectorized per-token Top-k Overlap Ratio, Overlap Mass (S/T), Overlap-Token Adv (Eq.7), Subset KL."""
    # s_ids, t_ids: [N, 16] int32; s_lp, t_lp: [N, 16] float32
    si = s_ids[:, :k]
    slp = s_lp[:, :k]
    ti = t_ids[:, :k]
    tlp = t_lp[:, :k]
    # match[n, i, j] = (si[n, i] == ti[n, j])
    match = (si[:, :, None] == ti[:, None, :])  # [N, k, k]
    in_t = match.any(axis=2)                     # [N, k]
    in_s = match.any(axis=1)                     # [N, k]
    ov_cnt = in_t.sum(axis=1)                    # [N]
    ov_ratio = ov_cnt / float(k)

    sp = np.exp(slp)
    tp = np.exp(tlp)
    s_mass = (sp * in_t).sum(axis=1)
    t_mass = (tp * in_s).sum(axis=1)

    # For Eq. 7 Overlap-Token Advantage: map matched teacher logprob for each student token in overlap
    # Since token IDs in top-k are unique, argmax along axis=2 gives the unique match index j
    j_idx = match.argmax(axis=2)                 # [N, k]
    matched_tlp = np.take_along_axis(tlp, j_idx, axis=1)  # [N, k]
    matched_tp = np.exp(matched_tlp)

    # Renormalize p_bar and q_bar over O_t = S_t^(p) \cap S_t^(q)
    p_bar_num = sp * in_t
    q_bar_num = matched_tp * in_t
    p_sum = np.maximum(p_bar_num.sum(axis=1, keepdims=True), 1e-12)
    q_sum = np.maximum(q_bar_num.sum(axis=1, keepdims=True), 1e-12)
    p_bar = p_bar_num / p_sum
    q_bar = q_bar_num / q_sum
    # A_t(v) = p_bar(v) * (log q_bar(v) - log p_bar(v)), averaged over |O_t|
    log_ratio = np.where(in_t, np.log(np.maximum(q_bar, 1e-30)) - np.log(np.maximum(p_bar, 1e-30)), 0.0)
    term = p_bar * log_ratio
    valid_ov = ov_cnt > 0
    # Eq. 7 divides by |O_t|; also compute unnormalized -KL(p_bar || q_bar) = sum_{v in O_t} term
    m_adv_eq7 = np.where(valid_ov, term.sum(axis=1) / np.maximum(ov_cnt, 1), 0.0)
    neg_kl_ov = np.where(valid_ov, term.sum(axis=1), 0.0)
    return ov_ratio, s_mass, t_mass, m_adv_eq7, neg_kl_ov, valid_ov


def analyze_deepseek_pair(name, rows, s_scores, t_scores):
    """Compute complete Rethinking-OPD + ESC + V4-80/20 + Compass diagnostic suite for one same-tokenizer pair."""
    esc_list = []
    seq_adv_means = []
    seq_adv_stds = []
    seq_correct = []
    seq_qids = []
    seq_normal_eos = []

    all_hs, all_ht, all_et, all_adv = [], [], [], []
    all_ov4, all_ov16, all_sm16, all_tm16, all_madv16, all_klov16 = [], [], [], [], [], []
    depth_bins = [{'hs': [], 'ht': [], 'ov16': [], 'adv': [], 'abs_adv': []} for _ in range(4)]

    for r in rows:
        i = r['index']
        s_lp_tok = s_scores[i]['sampled_logps'].numpy().astype(np.float64)
        t_lp_tok = t_scores[i]['sampled_logps'].numpy().astype(np.float64)
        hs = s_scores[i]['h16'].numpy().astype(np.float64)
        ht = t_scores[i]['h16'].numpy().astype(np.float64)
        n = len(hs)
        if n < 4:
            continue

        adv = t_lp_tok - s_lp_tok
        esc = _pearson_np(hs, ht)
        if not math.isnan(esc):
            esc_list.append(esc)

        # Standardized entropy residual e_t = H_S_tilde - r * H_T_tilde (exact Lemma 1 definition)
        s_std = float(hs.std())
        t_std = float(ht.std())
        if s_std > 1e-8 and t_std > 1e-8 and not math.isnan(esc):
            et = (hs - hs.mean()) / s_std - esc * ((ht - ht.mean()) / t_std)
        else:
            et = np.zeros(n, dtype=np.float64)

        s_ids = s_scores[i]['top_ids'].numpy()
        s_tlp = s_scores[i]['top_logps'].numpy().astype(np.float32)
        t_ids = t_scores[i]['top_ids'].numpy()
        t_tlp = t_scores[i]['top_logps'].numpy().astype(np.float32)

        ov4, _, _, _, _, _ = _overlap_stats_seq(s_ids, s_tlp, t_ids, t_tlp, k=4)
        ov16, sm16, tm16, madv16, neg_kl_ov16, valid_ov16 = _overlap_stats_seq(s_ids, s_tlp, t_ids, t_tlp, k=16)

        seq_adv_means.append(float(adv.mean()))
        seq_adv_stds.append(float(adv.std()))
        seq_correct.append(bool(r['correct']))
        seq_qids.append(r['question_id'])
        seq_normal_eos.append(bool(r['normal_eos']))

        all_hs.append(hs)
        all_ht.append(ht)
        all_et.append(et)
        all_adv.append(adv)
        all_ov4.append(ov4)
        all_ov16.append(ov16)
        all_sm16.append(sm16)
        all_tm16.append(tm16)
        all_madv16.append(madv16[valid_ov16])
        all_klov16.append(-neg_kl_ov16[valid_ov16])

        # Depth quartiles (Rethinking OPD §6.1)
        edges = np.linspace(0, n, 5, dtype=int)
        for b in range(4):
            lo, hi = edges[b], edges[b + 1]
            if hi > lo:
                depth_bins[b]['hs'].append(float(hs[lo:hi].mean()))
                depth_bins[b]['ht'].append(float(ht[lo:hi].mean()))
                depth_bins[b]['ov16'].append(float(ov16[lo:hi].mean()))
                depth_bins[b]['adv'].append(float(adv[lo:hi].mean()))
                depth_bins[b]['abs_adv'].append(float(np.abs(adv[lo:hi]).mean()))

    hs_cat = np.concatenate(all_hs)
    ht_cat = np.concatenate(all_ht)
    et_cat = np.concatenate(all_et)
    adv_cat = np.concatenate(all_adv)
    abs_adv_cat = np.abs(adv_cat)
    ov4_cat = np.concatenate(all_ov4)
    ov16_cat = np.concatenate(all_ov16)
    sm16_cat = np.concatenate(all_sm16)
    tm16_cat = np.concatenate(all_tm16)
    madv16_cat = np.concatenate(all_madv16)
    klov16_cat = np.concatenate(all_klov16)

    # Sequence-level RA-Margin & AUROC (Rethinking OPD §6.2 Fig. 14)
    seq_adv_np = np.array(seq_adv_means, dtype=np.float64)
    seq_corr_np = np.array(seq_correct, dtype=bool)
    seq_eos_np = np.array(seq_normal_eos, dtype=bool)

    groups_all = defaultdict(list)
    groups_eos = defaultdict(list)
    for idx, (qid, is_eos) in enumerate(zip(seq_qids, seq_normal_eos)):
        groups_all[qid].append(idx)
        if is_eos:
            groups_eos[qid].append(idx)

    sq_all_margins = [
        float(seq_adv_np[idxs][seq_corr_np[idxs]].mean() - seq_adv_np[idxs][~seq_corr_np[idxs]].mean())
        for idxs in groups_all.values()
        if seq_corr_np[idxs].any() and (~seq_corr_np[idxs]).any()
    ]
    sq_eos_margins = [
        float(seq_adv_np[idxs][seq_corr_np[idxs]].mean() - seq_adv_np[idxs][~seq_corr_np[idxs]].mean())
        for idxs in groups_eos.values()
        if seq_corr_np[idxs].any() and (~seq_corr_np[idxs]).any()
    ]

    ra_all = float(seq_adv_np[seq_corr_np].mean() - seq_adv_np[~seq_corr_np].mean())
    ra_sq = float(np.mean(sq_all_margins)) if sq_all_margins else float('nan')
    auroc_global = auc(seq_corr_np, seq_adv_np)
    auroc_sq = same_question_auc(seq_corr_np, seq_adv_np, list(groups_all.values()))['auc']

    eos_c = seq_adv_np[seq_eos_np & seq_corr_np]
    eos_w = seq_adv_np[seq_eos_np & (~seq_corr_np)]
    ra_eos = float(eos_c.mean() - eos_w.mean()) if len(eos_c) and len(eos_w) else float('nan')
    ra_eos_sq = float(np.mean(sq_eos_margins)) if sq_eos_margins else float('nan')
    auroc_eos = auc(seq_corr_np[seq_eos_np], seq_adv_np[seq_eos_np]) if len(eos_c) and len(eos_w) else float('nan')

    # V4 80/20 Bucket Breakdown
    q80 = float(np.quantile(hs_cat, 0.80))
    total_l1 = float(abs_adv_cat.sum())
    buckets = {
        'ALL': np.ones_like(hs_cat, dtype=bool),
        'Low_HS_80pct': hs_cat <= q80,
        'Low_HS_aligned_HT<0.1': (hs_cat <= q80) & (ht_cat < 0.1),
        'Low_HS_spike_HT>0.3': (hs_cat <= q80) & (ht_cat > 0.3),
        'High_HS_Top20pct': hs_cat > q80,
        'High_HS_et>0_T_sharper': (hs_cat > q80) & (et_cat > 0),
        'High_HS_et<0_T_flatter': (hs_cat > q80) & (et_cat < 0),
    }
    bucket_report = {}
    for bname, mask in buckets.items():
        cnt = int(mask.sum())
        if cnt == 0:
            bucket_report[bname] = {'frac': 0.0}
            continue
        bucket_report[bname] = {
            'frac': float(cnt / len(hs_cat)),
            'l1_adv_share': float(abs_adv_cat[mask].sum() / total_l1),
            'H_S': float(hs_cat[mask].mean()),
            'H_T': float(ht_cat[mask].mean()),
            'H_gap_abs': float(np.abs(ht_cat[mask] - hs_cat[mask]).mean()),
            'e_t': float(et_cat[mask].mean()),
            'adv_mean': float(adv_cat[mask].mean()),
            'abs_adv_mean': float(abs_adv_cat[mask].mean()),
            'adv_std': float(adv_cat[mask].std()),
            'ov16': float(ov16_cat[mask].mean()),
        }

    # Depth profile
    depth_report = [
        {
            'quartile': f'Q{b+1}',
            'H_S': float(np.mean(depth_bins[b]['hs'])),
            'H_T': float(np.mean(depth_bins[b]['ht'])),
            'H_gap_signed': float(np.mean(depth_bins[b]['ht']) - np.mean(depth_bins[b]['hs'])),
            'ov16': float(np.mean(depth_bins[b]['ov16'])),
            'adv_mean': float(np.mean(depth_bins[b]['adv'])),
            'abs_adv_mean': float(np.mean(depth_bins[b]['abs_adv'])),
        }
        for b in range(4)
    ]

    return {
        'name': name,
        'n_trajectories': len(seq_adv_means),
        'n_tokens': int(len(hs_cat)),
        'student_acc': float(seq_corr_np.mean()),
        'normal_eos_frac': float(seq_eos_np.mean()),
        'q80_H_S': q80,
        # ESC & Entropy
        'esc_median': float(np.median(esc_list)),
        'esc_mean': float(np.mean(esc_list)),
        'esc_p10': float(np.quantile(esc_list, 0.10)),
        'esc_p25': float(np.quantile(esc_list, 0.25)),
        'H_S_mean': float(hs_cat.mean()),
        'H_T_mean': float(ht_cat.mean()),
        'H_gap_abs': float(np.abs(ht_cat - hs_cat).mean()),
        'H_gap_signed': float((ht_cat - hs_cat).mean()),
        # Rethinking OPD dynamic metrics (§2.3)
        'overlap_k4': float(ov4_cat.mean()),
        'overlap_k16': float(ov16_cat.mean()),
        'overlap_s_mass_k16': float(sm16_cat.mean()),
        'overlap_t_mass_k16': float(tm16_cat.mean()),
        'overlap_token_adv_eq7': float(madv16_cat.mean()),
        'overlap_subset_kl_k16': float(klov16_cat.mean()),
        # Sequence Reward / Margin / AUROC (§6.2)
        'ra_all': ra_all,
        'ra_same_q': ra_sq,
        'ra_eos': ra_eos,
        'ra_eos_same_q': ra_eos_sq,
        'auroc_global': auroc_global,
        'auroc_same_q': auroc_sq,
        'auroc_eos': auroc_eos,
        'seq_adv_correct_mean': float(seq_adv_np[seq_corr_np].mean()),
        'seq_adv_wrong_mean': float(seq_adv_np[~seq_corr_np].mean()),
        # Advantage magnitude / Anisotropy / SNR (§6.2 & Compass §3.2)
        'adv_tok_mean': float(adv_cat.mean()),
        'adv_tok_std': float(adv_cat.std()),
        'adv_tok_snr': float(abs(adv_cat.mean()) / max(float(adv_cat.std()), 1e-12)),
        'adv_seq_between_std': float(seq_adv_np.std()),
        'adv_seq_within_std_mean': float(np.mean(seq_adv_stds)),
        'adv_pos_frac': float((adv_cat > 0).mean()),
        'abs_adv_mean': float(abs_adv_cat.mean()),
        'abs_adv_q50': float(np.quantile(abs_adv_cat, 0.50)),
        'abs_adv_q75': float(np.quantile(abs_adv_cat, 0.75)),
        'abs_adv_q90': float(np.quantile(abs_adv_cat, 0.90)),
        'abs_adv_gt_0.5_frac': float((abs_adv_cat > 0.5).mean()),
        'abs_adv_gt_1.0_frac': float((abs_adv_cat > 1.0).mean()),
        # Breakdowns
        'buckets_80_20': bucket_report,
        'depth_quartiles': depth_report,
    }, adv_cat, hs_cat, seq_adv_np


def analyze_cached_qwen3_reference():
    """Load already-cached Qwen3-4B <- Qwen3.5-35B-A3B scores purely on CPU for direct calibration."""
    base_s0 = ROOT / BASE_S0_OUTPUT
    s0_v2 = ROOT / S0_V2_OUTPUT
    trajs = torch.load(committed_file(base_s0 / 'alignment', 'trajectories.pt'), weights_only=True, map_location='cpu')
    mode = read_json(committed_file(base_s0 / 'gradients', 'cosine.json'))['alignment']
    rolls_audit = [r for r in read_json(committed_file(base_s0 / 'graded', 'rollouts.json'))[512:]
                   if not r['repeated_without_eos']]
    s_es = _load_condition_scores(s0_v2 / 'scores' / 'student_easysteer')
    van = _load_condition_scores(s0_v2 / 'scores' / 'vanilla_easysteer')
    v3_03 = _load_condition_scores(s0_v2 / 'scores' / 'v3_pref512_l35_slerp_0.03')
    v3_05 = _load_condition_scores(s0_v2 / 'scores' / 'v3_pref512_l35_slerp_0.05')
    ref = load_scores(base_s0, 'reference')
    rows = [r for r in advantage_rows(trajs, van, ref, mode) if r['index'] != 247]

    def _span_means_np(arr, starts, ends):
        cs = np.empty(len(arr) + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(arr, dtype=np.float64, out=cs[1:])
        return (cs[ends] - cs[starts]) / (ends - starts)

    def summarize_qwen(label, t_ctrl, use_ref=False):
        esc_list, seq_adv, seq_corr, seq_qids, seq_eos = [], [], [], [], []
        all_hs, all_ht, all_et, all_adv = [], [], [], []
        for r in rows:
            i = r['index']
            al = trajs[i]['alignment']
            units = [u for u in al['units'] if u['valid']]
            ss = np.array([u['ranges']['student'][0] for u in units], dtype=np.int64)
            se = np.array([u['ranges']['student'][1] for u in units], dtype=np.int64)
            ts = np.array([u['ranges']['teacher'][0] for u in units], dtype=np.int64)
            te = np.array([u['ranges']['teacher'][1] for u in units], dtype=np.int64)
            hs = _span_means_np(s_es[i]['h16'].float().numpy(), ss, se)
            ht = _span_means_np(t_ctrl[i]['h16'].float().numpy(), ts, te)
            esc = _pearson_np(hs, ht)
            if not math.isnan(esc):
                esc_list.append(esc)
            if hs.std() > 1e-8 and ht.std() > 1e-8 and not math.isnan(esc):
                et = (hs - hs.mean()) / hs.std() - esc * ((ht - ht.mean()) / ht.std())
            else:
                et = np.zeros_like(hs)

            t_lp = native_logprob_means(al, 'teacher', t_ctrl[i]['logps'])[r['mask']].float().numpy()
            if use_ref:
                b_lp = native_logprob_means(al, 'reference', ref[i]['logps'])[r['mask']].float().numpy()
            else:
                b_lp = r['student'].float().numpy()
            adv = t_lp - b_lp
            seq_adv.append(float(adv.mean()))
            seq_corr.append(bool(r['correct']))
            seq_qids.append(r['question_id'])
            seq_eos.append(bool(rolls_audit[i]['normal_eos']))
            all_hs.append(hs); all_ht.append(ht); all_et.append(et); all_adv.append(adv)

        hs_c = np.concatenate(all_hs); ht_c = np.concatenate(all_ht)
        et_c = np.concatenate(all_et); adv_c = np.concatenate(all_adv)
        abs_c = np.abs(adv_c)
        sa = np.array(seq_adv); sc = np.array(seq_corr, dtype=bool); seos = np.array(seq_eos, dtype=bool)
        grp = defaultdict(list)
        for idx, qid in enumerate(seq_qids):
            grp[qid].append(idx)
        sq_m = [float(sa[idxs][sc[idxs]].mean() - sa[idxs][~sc[idxs]].mean())
                for idxs in grp.values() if sc[idxs].any() and (~sc[idxs]).any()]
        q80 = float(np.quantile(hs_c, 0.80))
        return {
            'name': label,
            'n_trajectories': len(sa),
            'student_acc': float(sc.mean()),
            'esc_median': float(np.median(esc_list)),
            'esc_mean': float(np.mean(esc_list)),
            'esc_p10': float(np.quantile(esc_list, 0.10)),
            'H_S_mean': float(hs_c.mean()),
            'H_T_mean': float(ht_c.mean()),
            'H_gap_abs': float(np.abs(ht_c - hs_c).mean()),
            'H_gap_signed': float((ht_c - hs_c).mean()),
            'ra_all': float(sa[sc].mean() - sa[~sc].mean()),
            'ra_same_q': float(np.mean(sq_m)),
            'auroc_global': auc(sc, sa),
            'auroc_same_q': same_question_auc(sc, sa, list(grp.values()))['auc'],
            'adv_tok_mean': float(adv_c.mean()),
            'adv_tok_std': float(adv_c.std()),
            'adv_tok_snr': float(abs(adv_c.mean()) / max(float(adv_c.std()), 1e-12)),
            'adv_pos_frac': float((adv_c > 0).mean()),
            'abs_adv_mean': float(abs_c.mean()),
            'abs_adv_gt_1.0_frac': float((abs_c > 1.0).mean()),
            'low_hs_spike_frac': float(((hs_c <= q80) & (ht_c > 0.3)).mean()),
            'high_hs_et_pos_frac': float(((hs_c > q80) & (et_c > 0)).mean()),
            'high_hs_et_neg_frac': float(((hs_c > q80) & (et_c < 0)).mean()),
        }

    # Also compute CompassOPD §3.2 Fig.1(c) sign agreement for Qwen3.5-0.8B vs Qwen3.5-35B-A3B
    a_35b, a_08b = [], []
    for r in rows:
        a_35b.append(r['vanilla'].float().numpy())
        a_08b.append(r['bias'].float().numpy())
    a_35b = np.concatenate(a_35b); a_08b = np.concatenate(a_08b)
    qwen_sign_agree = float((np.sign(a_35b) == np.sign(a_08b)).mean())
    qwen_pearson = _pearson_np(a_35b, a_08b)

    return {
        'qwen3_vanilla': summarize_qwen('Qwen3-4B <- Qwen3.5-35B (Vanilla)', van, use_ref=False),
        'qwen3_v3_a003': summarize_qwen('Qwen3-4B <- Qwen3.5-35B (V3 L35 a=0.03)', v3_03, use_ref=False),
        'qwen3_v3_a005': summarize_qwen('Qwen3-4B <- Qwen3.5-35B (V3 L35 a=0.05)', v3_05, use_ref=False),
        'qwen3_compass': summarize_qwen('Qwen3-4B <- CompassOPD (35B - 0.8B)', van, use_ref=True),
        'qwen3_compass_fig1c': {
            'sign_agree_0.8B_vs_35B': qwen_sign_agree,
            'pearson_A08B_vs_A35B': qwen_pearson,
        },
    }


def run_analyze():
    _, audit_questions = question_split()
    r_stage, _ = rollout_stage_obj(audit_questions)
    rollout_path = r_stage.output / 'rollouts.json'
    rows_all = read_json(rollout_path)
    # Match our Qwen3 S0-v2 filter: exclude repeated_without_eos
    rows = [r for r in rows_all if not r['repeated_without_eos'] and r['token_count'] >= 4]

    s_scores = torch.load(OUT_ROOT / 'scores' / 'student_1.5b' / 'scores.pt', map_location='cpu', weights_only=True)
    j_scores = torch.load(OUT_ROOT / 'scores' / 'justrl_1.5b' / 'scores.pt', map_location='cpu', weights_only=True)
    d7_scores = torch.load(OUT_ROOT / 'scores' / 'r1_distill_7b' / 'scores.pt', map_location='cpu', weights_only=True)

    rep_justrl, adv_j, hs_j, seq_j = analyze_deepseek_pair(
        'DS-1.5B <- JustRL-1.5B (SUCCESS pair)', rows, s_scores, j_scores
    )
    rep_7b, adv_7b, hs_7b, seq_7b = analyze_deepseek_pair(
        'DS-1.5B <- R1-Distill-7B (FAIL pair)', rows, s_scores, d7_scores
    )

    # Cross-teacher Compass-style agreement between JustRL-1.5B and R1-Distill-7B
    q80 = float(np.quantile(hs_j, 0.80))
    low_m = hs_j <= q80
    high_m = hs_j > q80
    top25_j = np.abs(adv_j) >= np.quantile(np.abs(adv_j), 0.75)
    cross_teacher = {
        'sign_agree_all': float((np.sign(adv_j) == np.sign(adv_7b)).mean()),
        'sign_agree_low_hs': float((np.sign(adv_j[low_m]) == np.sign(adv_7b[low_m])).mean()),
        'sign_agree_high_hs': float((np.sign(adv_j[high_m]) == np.sign(adv_7b[high_m])).mean()),
        'sign_agree_top25_abs_justrl': float((np.sign(adv_j[top25_j]) == np.sign(adv_7b[top25_j])).mean()),
        'tok_pearson_A_justrl_vs_7b': _pearson_np(adv_j, adv_7b),
        'seq_pearson_r_justrl_vs_7b': _pearson_np(seq_j, seq_7b),
        # Also treat 7B vs JustRL difference like Compass Delta_T
        'mean_abs_diff_justrl_minus_7b': float(np.abs(adv_j - adv_7b).mean()),
    }

    qwen_ref = analyze_cached_qwen3_reference()

    # Rollout health summary
    n_total = len(rows_all)
    n_rep = sum(r['repeated_without_eos'] for r in rows_all)
    n_eos = sum(r['normal_eos'] for r in rows_all)
    n_len = sum(r['finish_reason'] == 'length' for r in rows_all)
    lens = [r['token_count'] for r in rows]

    full_report = {
        'rollout_summary': {
            'dataset': 'OpenThoughts-3-Math audit split (128 questions x 4 seeds)',
            'total_rollouts': n_total,
            'retained_non_rep': len(rows),
            'repeated_without_eos': n_rep,
            'normal_eos': n_eos,
            'length_truncated': n_len,
            'student_acc_all': float(np.mean([r['correct'] for r in rows_all])),
            'student_acc_retained': float(np.mean([r['correct'] for r in rows])),
            'mean_tokens_retained': float(np.mean(lens)),
            'median_tokens_retained': float(np.median(lens)),
        },
        'deepseek_success_justrl_1.5b': rep_justrl,
        'deepseek_fail_r1_distill_7b': rep_7b,
        'deepseek_cross_teacher_compass': cross_teacher,
        'qwen3_cached_reference': qwen_ref,
    }
    out_path = OUT_ROOT / 'summary.json'
    atomic_json(out_path, full_report)

    # Pretty print comprehensive comparison table
    print('\n' + '=' * 108)
    print('RETHINKING-OPD VERIFIED PAIRS vs CACHED QWEN3 CROSS-FAMILY PAIR (OpenThoughts-3-Math 128Q x 4)')
    print('=' * 108)
    rs = full_report['rollout_summary']
    print(f"DS-1.5B Rollouts: retained={rs['retained_non_rep']}/{rs['total_rollouts']} "
          f"(EOS={rs['normal_eos']}, len_trunc={rs['length_truncated']}, rep={rs['repeated_without_eos']}) | "
          f"Acc={100*rs['student_acc_retained']:.1f}% | MeanTok={rs['mean_tokens_retained']:.0f} (Med={rs['median_tokens_retained']:.0f})")
    print('-' * 108)
    cols = [
        ('DS-1.5B <- JustRL-1.5B (SUCC)', rep_justrl),
        ('DS-1.5B <- R1-7B (FAIL)', rep_7b),
        ('Qwen3-4B <- Q3.5-35B (Van)', qwen_ref['qwen3_vanilla']),
        ('Qwen3-4B <- Q3.5-35B (V3 .03)', qwen_ref['qwen3_v3_a003']),
        ('Qwen3-4B <- Compass(35-0.8)', qwen_ref['qwen3_compass']),
    ]
    metrics_rows = [
        ('ESC median', 'esc_median', '{:.4f}'),
        ('ESC mean', 'esc_mean', '{:.4f}'),
        ('ESC p10', 'esc_p10', '{:.4f}'),
        ('H_S mean (H16)', 'H_S_mean', '{:.4f}'),
        ('H_T mean (H16)', 'H_T_mean', '{:.4f}'),
        ('Entropy Gap |H_T-H_S|', 'H_gap_abs', '{:.4f}'),
        ('Signed H_T - H_S', 'H_gap_signed', '{:+.4f}'),
        ('Top-4 Overlap Ratio', 'overlap_k4', '{:.4f}'),
        ('Top-16 Overlap Ratio', 'overlap_k16', '{:.4f}'),
        ('Overlap S-Mass (k=16)', 'overlap_s_mass_k16', '{:.4f}'),
        ('Overlap T-Mass (k=16)', 'overlap_t_mass_k16', '{:.4f}'),
        ('Overlap-Tok Adv (Eq.7)', 'overlap_token_adv_eq7', '{:+.5f}'),
        ('Overlap Subset KL (k=16)', 'overlap_subset_kl_k16', '{:.4f}'),
        ('RA-Margin (All)', 'ra_all', '{:+.4f}'),
        ('RA-Margin (Same-Q)', 'ra_same_q', '{:+.4f}'),
        ('RA-Margin (EOS only)', 'ra_eos', '{:+.4f}'),
        ('AUROC (Global, Fig.14)', 'auroc_global', '{:.4f}'),
        ('AUROC (Same-Q)', 'auroc_same_q', '{:.4f}'),
        ('Tok Adv mean', 'adv_tok_mean', '{:+.4f}'),
        ('Tok Adv std', 'adv_tok_std', '{:.4f}'),
        ('Tok Adv SNR |m|/s', 'adv_tok_snr', '{:.4f}'),
        ('Tok Adv > 0 frac', 'adv_pos_frac', '{:.4f}'),
        ('|A_t| mean', 'abs_adv_mean', '{:.4f}'),
        ('|A_t| > 1.0 frac', 'abs_adv_gt_1.0_frac', '{:.4f}'),
    ]
    hdr = f"{'Metric':26s}" + ''.join(f" | {lbl:16s}" for lbl, _ in cols)
    print(hdr)
    print('-' * len(hdr))
    for mlabel, mkey, fmt in metrics_rows:
        vals = []
        for _, d in cols:
            v = d.get(mkey, None)
            vals.append(f"{fmt.format(v):>16s}" if v is not None and not (isinstance(v, float) and math.isnan(v)) else f"{'N/A':>16s}")
        print(f"{mlabel:26s}" + ''.join(f" | {s}" for s in vals))

    print('\n=== DeepSeek V4 80/20 Entropy Buckets (Success: JustRL-1.5B vs Fail: R1-Distill-7B) ===')
    for title, rep in [('SUCCESS: JustRL-1.5B', rep_justrl), ('FAIL: R1-Distill-7B', rep_7b)]:
        print(f'\n--- {title} (q80(H_S)={rep["q80_H_S"]:.4f}) ---')
        print(f"{'Bucket':25s} | {'Frac':6s} | {'|A|Share':8s} | {'H_S':6s} | {'H_T':6s} | {'|dH|':6s} | {'e_t':7s} | {'A_mean':7s} | {'|A|mean':7s} | {'Ov@16':6s}")
        for bk, bv in rep['buckets_80_20'].items():
            if bv['frac'] == 0:
                continue
            print(f"{bk:25s} | {100*bv['frac']:5.1f}% | {100*bv['l1_adv_share']:7.1f}% | {bv['H_S']:6.4f} | "
                  f"{bv['H_T']:6.4f} | {bv['H_gap_abs']:6.4f} | {bv['e_t']:+7.4f} | {bv['adv_mean']:+7.4f} | "
                  f"{bv['abs_adv_mean']:7.4f} | {bv['ov16']:6.4f}")

    print('\n=== Cross-Teacher Compass Sign Agreement ===')
    print(f"DeepSeek (JustRL-1.5B vs R1-7B): sign_all={100*cross_teacher['sign_agree_all']:.1f}%, "
          f"low_HS={100*cross_teacher['sign_agree_low_hs']:.1f}%, high_HS={100*cross_teacher['sign_agree_high_hs']:.1f}%, "
          f"top25_|A_J|={100*cross_teacher['sign_agree_top25_abs_justrl']:.1f}%, "
          f"tok_r={cross_teacher['tok_pearson_A_justrl_vs_7b']:.4f}, seq_r={cross_teacher['seq_pearson_r_justrl_vs_7b']:.4f}")
    q1c = qwen_ref['qwen3_compass_fig1c']
    print(f"Qwen3.5  (0.8B vs 35B on Q3-4B): sign_all={100*q1c['sign_agree_0.8B_vs_35B']:.1f}%, "
          f"tok_r={q1c['pearson_A08B_vs_A35B']:.4f}")
    print(f'\nSaved full report to {out_path}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['all', 'rollout_student', 'score_justrl', 'score_7b', 'analyze'], default='all')
    args = parser.parse_args()
    if args.stage == 'all':
        script = str(Path(__file__).resolve())
        for st in ('rollout_student', 'score_justrl', 'score_7b', 'analyze'):
            print(f'\n>>> Running stage: {st}', flush=True)
            subprocess.check_call([sys.executable, script, '--stage', st], cwd=ROOT)
    elif args.stage == 'rollout_student':
        run_rollout_and_student_score()
    elif args.stage == 'score_justrl':
        run_score_role('justrl_1.5b')
    elif args.stage == 'score_7b':
        run_score_role('r1_distill_7b')
    elif args.stage == 'analyze':
        run_analyze()


if __name__ == '__main__':
    main()
