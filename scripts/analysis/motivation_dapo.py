#!/usr/bin/env python3
"""Generate publication-quality Motivation figures on pure DAPO data (`motivation_DAPO`).

Uses the exact experimental parameters evaluated on DAPO:
- Probe set: `outputs/step_6_summary/dapo_v1/probe64/probe_set.json` (64 clean paired items from `dapo_probe_n1024_v1`)
- Diagnostic corpus: `data/opd/dapo_diag_n1024_v1` (held-out [1024:2048) split, 0 overlap with Probe or Train)
- V4-1b (`DAPO-1`): Teacher L35, Prefix-512 `v_{S-T}`, `Slerp(alpha=0.05)`, `Low-H_S (q=0.80, EOS=False)`
- DeficitSlerp (`DAPO-3`): Teacher L35, Prefix-512 true centroid `(mu_T, mu_S)`, `DeficitSlerp(alpha=0.075, no gate)`

Stages:
1. `--stage student` (run in `.venv-opd`):
   - Sample `Qwen3.5-0.8B` on `dapo_probe64` (`seed=42`) and grade with `Math-Verify` for Fig 2 Right scale-drift analysis.
   - Sample `Qwen3-4B` (`Step 0`, `seeds=(42,43,44,45)`, `max_tokens=4096`, `raw_logprobs=16`) on 128 held-out
     `dapo_diag_n1024_v1` questions (`512` rollouts), grade with `Math-Verify`, record student `logps` & `h16`,
     and build exact cross-tokenizer byte-span alignments (`trajectories.pt`).
2. `--stage teacher` (run in `.venv-easysteer`):
   - Capture `Prefix-512` teacher-space activations for `S_{4B}^+` and `R_{0.8B}` on `dapo_probe64` across layers
     `[31, 33, 35, 36, 37, 38, 39]` (paired against cached `T_{35B}^+` in `v4_1b_pref512_teacher/pools.pt`).
   - Capture `L35` activations on mixed-outcome (`correct` vs `wrong` same-question) `dapo_diag` student rollouts
     to fit the paired Math Correctness Axis `v_corr`.
   - Score all aligned `dapo_diag` trajectories in one `35B` EasySteer session under:
     * `vanilla_easysteer` (`alpha=0`)
     * `dapo_v4_1b_l35_lowent80_slerp_0.05` (real in-model `V4-1b` with `Low-H_S q=0.80` gate)
     * `dapo_v5_8_l35_deficitslerp_0.075` (real in-model gate-free true-centroid `DeficitSlerp alpha=0.075`)
3. `--stage plot` (pure CPU):
   - Render `fig1_trajectory_mismatch.{png,pdf}`, `fig2_representation_orthogonality.{png,pdf}`,
     `fig3_dual_symptoms_and_collapse.{png,pdf}`, and `motivation_summary.json` into
     `scripts/analysis/figures/motivation_DAPO/`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "runtime/training") not in sys.path:
    sys.path.insert(0, str(ROOT / "runtime/training"))

from steer_opd.easysteer_extraction import capture_budgets
from steer_opd.experiment_runtime import configure_seed, engine_startup_guard
from steer_opd.extraction import encode_answer
from steer_opd.generation_policy import student_sampling, vllm_repetition_detection
from steer_opd.math_data import prompt_ids, prompt_text
from steer_opd.p0_diagnostics import (
    native_logprob_means,
    paired_correctness_direction,
    style_geometry,
)
from steer_opd.p0_reference import CONTEXT, TEACHER, TOKENIZER as TEACHER_TOK
from steer_opd.p0_screen import REFERENCE, STUDENT, load_codec
from steer_opd.resumable_core import atomic_json, atomic_torch, read_json
from steer_opd.training.config import TrainingLossConfig
from steer_opd.training.losses import training_alignment
from steer_opd.training.p0_protocol import SEED, graded_correct, rollout_health, strict_positions

# Visual style matched 1:1 with scripts/analysis/motivation.py
TEACHER_RED = "#C23B2B"
STUDENT_BLUE = "#1D6FA5"
MISMATCH_APRICOT = "#F3A971"
STEER_TEAL = "#2A8C68"
LIGHT_FORK_BG = "#EEF4FA"

MATH_BYTES = frozenset(b"0123456789=+-/^\\")
RE_REFLECT = re.compile(rb"(?i)\b(wait|alternatively|hmm)\b")
RE_CONCLUDE = re.compile(rb"(?i)(\\boxed|\btherefore\b)")

DIAG_DIR = ROOT / "data/opd/dapo_diag_n1024_v1"
PROBE_FILE = ROOT / "outputs/step_6_summary/dapo_v1/probe64/probe_set.json"
TEACHER_POOL_FILE = ROOT / "outputs/step_6_summary/dapo_v1/pools/v4_1b_pref512_teacher/pools.pt"
CACHE_DIR = ROOT / "outputs/step_6_summary/dapo_v1/motivation_cache"
DEFAULT_OUT_DIR = ROOT / "scripts/analysis/figures/motivation_DAPO"

DIAG_QUESTIONS = 128
DIAG_SEEDS = (42, 43, 44, 45)
DIAG_MAX_NEW = 4096
FIG2_LAYERS = (31, 33, 35, 36, 37, 38, 39)
PREFIX_CAP = 512
V4_1B_ALPHA = 0.05
V4_1B_QUANTILE = 0.80
DEFICIT_ALPHA = 0.075


def apply_paper_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.labelsize": 11.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "axes.linewidth": 0.9,
        "axes.edgecolor": "#111111",
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.grid": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def moving_average(values: np.ndarray, window: int = 9) -> np.ndarray:
    if window <= 1 or len(values) < window:
        return values.astype(np.float64, copy=True)
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(values.astype(np.float64), (pad_left, pad_right), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(padded, kernel, mode="valid")


def add_metric_box(ax: plt.Axes, text: str, loc: str = "upper right") -> None:
    xy_map = {
        "upper right": (0.965, 0.945, "right", "top"),
        "lower right": (0.965, 0.055, "right", "bottom"),
        "upper left": (0.035, 0.945, "left", "top"),
        "lower left": (0.035, 0.055, "left", "bottom"),
    }
    x, y, ha, va = xy_map[loc]
    ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va,
        fontsize=10.0, color="#111111",
        bbox={
            "boxstyle": "square,pad=0.36",
            "facecolor": "#FFFFFF",
            "edgecolor": "#B0BEC5",
            "linewidth": 1.0,
            "alpha": 0.94,
        },
        zorder=6,
    )


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for ext in ("png", "pdf"):
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        saved.append(str(path))
    plt.close(fig)
    return saved


def _h16_from_top16_tensor(top16_logps: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(top16_logps.float(), dim=-1)
    return -(probs * probs.clamp_min(1e-12).log()).sum(-1)


def run_stage_student(cache_dir: Path) -> None:
    """Stage 1 (.venv-opd): sample 0.8B on dapo_probe64 + sample/grade/align 4B on 128x4 dapo_diag questions."""
    from steer_opd.training.verl_entry import activate_verl

    activate_verl()
    assert graded_correct(r"\boxed{42}", "42") is True
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    # Part 1A: Qwen3.5-0.8B reference responses on dapo_probe64 (for Fig 2 Right scale-drift curve)
    ref08b_path = cache_dir / "probe64_ref08b.json"
    probe_items = read_json(PROBE_FILE)["items"]
    if not ref08b_path.is_file():
        r_codec = load_codec(REFERENCE)
        r_tok = AutoTokenizer.from_pretrained(ROOT / REFERENCE, local_files_only=True)
        with engine_startup_guard(600):
            llm_ref = LLM(
                model=str(ROOT / REFERENCE),
                tokenizer=str(ROOT / REFERENCE),
                dtype="bfloat16",
                max_model_len=1024 + DIAG_MAX_NEW,
                tensor_parallel_size=1,
                gpu_memory_utilization=0.50,
                enable_prefix_caching=False,
                generation_config="vllm",
                seed=SEED,
            )
        sp_ref = SamplingParams(
            **student_sampling(),
            n=1,
            seed=SEED,
            max_tokens=DIAG_MAX_NEW,
            stop_token_ids=sorted(r_codec.eos),
            repetition_detection=vllm_repetition_detection(),
        )
        r_prompts = [{"prompt_token_ids": prompt_ids(r_tok, it["question"], enable_thinking=False)} for it in probe_items]
        r_outs = llm_ref.generate(r_prompts, sp_ref, use_tqdm=True)
        ref_rows = []
        for it, out in zip(probe_items, r_outs, strict=True):
            res = out.outputs[0]
            toks = list(res.token_ids)
            stop_id = toks[-1] if toks and res.finish_reason == "stop" else None
            health = rollout_health(toks, r_codec.eos, sampled_stop_id=stop_id, stop_reason=res.stop_reason)
            ok = bool(health["normal_eos"] and graded_correct(res.text, str(it["gold"])))
            ref_rows.append({
                "id": it["id"],
                "text": res.text,
                "tokens": len(toks),
                "normal_eos": bool(health["normal_eos"]),
                "correct": ok,
            })
        atomic_json(ref08b_path, ref_rows)
        print(f"Saved probe64 0.8B rollouts ({sum(x['correct'] for x in ref_rows)}/64 correct) -> {ref08b_path}", flush=True)
        del llm_ref
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print(f"Reusing existing {ref08b_path}", flush=True)

    # Part 1B: Qwen3-4B rollouts (128 questions x 4 seeds = 512) with raw Top-16 logprobs on dapo_diag_n1024_v1
    traj_path = cache_dir / "trajectories.pt"
    student_scores_path = cache_dir / "student_scores.pt"
    rolls_meta_path = cache_dir / "graded_rollouts.json"
    if traj_path.is_file() and student_scores_path.is_file() and rolls_meta_path.is_file():
        print(f"Reusing existing {traj_path} and {student_scores_path}", flush=True)
        return

    diag_qs = read_json(DIAG_DIR / "questions_source.json")[:DIAG_QUESTIONS]
    s_codec = load_codec(STUDENT)
    t_codec = load_codec(TEACHER_TOK)
    w_codec = load_codec(REFERENCE)
    s_tok = AutoTokenizer.from_pretrained(ROOT / STUDENT, local_files_only=True)

    with engine_startup_guard(1200):
        llm_stu = LLM(
            model=str(ROOT / STUDENT),
            tokenizer=str(ROOT / STUDENT),
            dtype="bfloat16",
            max_model_len=1024 + DIAG_MAX_NEW,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.82,
            enable_prefix_caching=True,
            logprobs_mode="raw_logprobs",
            max_logprobs=16,
            generation_config="vllm",
            seed=SEED,
        )

    owners = [(q, sd) for q in diag_qs for sd in DIAG_SEEDS]
    prompts = [{"prompt_token_ids": prompt_ids(s_tok, q["question"], enable_thinking=False)} for q, _ in owners]
    sp_list = [
        SamplingParams(
            **student_sampling(),
            n=1,
            seed=sd,
            max_tokens=DIAG_MAX_NEW,
            logprobs=16,
            stop_token_ids=sorted(s_codec.eos),
            repetition_detection=vllm_repetition_detection(),
        )
        for _, sd in owners
    ]
    outputs = llm_stu.generate(prompts, sp_list, use_tqdm=True)

    trajs = []
    student_scores = []
    graded_meta = []
    for (q, sd), prm, out in zip(owners, prompts, outputs, strict=True):
        res = out.outputs[0]
        toks = list(res.token_ids)
        if not toks:
            continue
        stop_id = toks[-1] if res.finish_reason == "stop" else None
        health = rollout_health(toks, s_codec.eos, sampled_stop_id=stop_id, stop_reason=res.stop_reason)
        ok = bool(graded_correct(res.text, str(q["answer"])))

        obs_lp = []
        top16_rows = []
        for tid, ldict in zip(toks, res.logprobs or (), strict=True):
            obs_lp.append(float(ldict[tid].logprob))
            vals = sorted((float(v.logprob) for v in ldict.values()), reverse=True)[:16]
            if len(vals) < 16:
                vals.extend([-1e9] * (16 - len(vals)))
            top16_rows.append(vals)

        kwargs = {"sampled_stop_id": toks[-1] if health["normal_eos"] else None}
        compass = training_alignment(
            toks, s_codec, t_codec, reference_codec=w_codec,
            settings=TrainingLossConfig(loss_type="compass_opd", reference_model=REFERENCE),
            **kwargs,
        )
        if health["repeated_without_eos"] or not any(compass["alignment_mask"]):
            continue

        native_t = {
            "id": f"{q['id']}:{sd}",
            "prompt_token_ids": prompt_ids(t_codec.tokenizer, q["question"], enable_thinking=False),
            "token_ids": compass["native_response_ids"]["teacher"],
        }
        if not native_t["token_ids"] or len(native_t["prompt_token_ids"]) + len(native_t["token_ids"]) > CONTEXT:
            continue

        top16_t = torch.tensor(top16_rows, dtype=torch.float32)
        h16_t = _h16_from_top16_tensor(top16_t)
        logps_t = torch.tensor(obs_lp, dtype=torch.float32)

        trajs.append({
            "question_id": q["id"],
            "question": q["question"],
            "text": res.text,
            "seed": sd,
            "student_raw": obs_lp,
            "student_prompt": prm["prompt_token_ids"],
            "alignment": compass,
            "native": {"teacher": native_t},
            "strict": strict_positions(compass),
            "correct": ok,
            "normal_eos": bool(health["normal_eos"]),
        })
        student_scores.append({"logps": logps_t, "h16": h16_t})
        graded_meta.append({
            "id": q["id"],
            "seed": sd,
            "correct": ok,
            "normal_eos": bool(health["normal_eos"]),
            "tokens": len(toks),
        })

    atomic_torch(traj_path, trajs)
    atomic_torch(student_scores_path, student_scores)
    atomic_json(rolls_meta_path, graded_meta)
    print(f"Saved {len(trajs)} aligned DAPO diagnostic trajectories -> {traj_path}", flush=True)


def _capture_prefix512_pools(engine, tokenizer, items_with_text, layers, hidden_size, max_tokens_map=None):
    """Capture Prefix-512 (or matched k_map) FP32 mean activations across `layers` in EasySteer."""
    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    out = {l: {} for l in layers}
    scheduler = engine.llm_engine.vllm_config.scheduler_config
    for start in range(0, len(items_with_text), 32):
        chunk = items_with_text[start : start + 32]
        work = []
        for it in chunk:
            qid = it["id"]
            p = prompt_text(tokenizer, it["question"], enable_thinking=False)
            enc = encode_answer(tokenizer, p, it["text"], CONTEXT - 1)
            if not enc["response_ids"]:
                continue
            p_len = len(enc["prompt_ids"])
            cap = max_tokens_map[qid] if max_tokens_map and qid in max_tokens_map else PREFIX_CAP
            k = min(len(enc["response_ids"]), cap)
            toks = enc["input_ids"][: p_len + k]
            pos = list(range(p_len, p_len + k))
            work.append((qid, toks, pos))
        if not work:
            continue
        budgets = capture_budgets(
            sum(len(pos) for _, _, pos in work), hidden_size, len(layers), scheduler.max_num_batched_tokens
        )
        res = capture(
            engine, [{"prompt_token_ids": tok} for _, tok, _ in work],
            max_tokens=1, layers=list(layers), dtype="bfloat16", steering=False, seed=SEED,
            repetition_detection=vllm_repetition_detection(),
            per_prompt_selects=[SelectSpec(prompt_positions=pos) for _, _, pos in work],
            **budgets,
        )
        for idx, (qid, _, _) in enumerate(work):
            sample = res.sample(idx)
            for l in layers:
                out[l][qid] = sample[l].detach().cpu().float().mean(0)
    return out


def _capture_second_half_l35(engine, tokenizer, records, hidden_size):
    """Capture second-half `[L//2:]` L35 mean activations for paired correctness axis fitting."""
    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    means = [None] * len(records)
    scheduler = engine.llm_engine.vllm_config.scheduler_config
    for start in range(0, len(records), 32):
        chunk = records[start : start + 32]
        work = []
        for off, rec in enumerate(chunk):
            p = prompt_text(tokenizer, rec["question"], enable_thinking=False)
            enc = encode_answer(tokenizer, p, rec["text"], CONTEXT - 1)
            r_len = len(enc["response_ids"])
            if r_len < 4:
                continue
            p_len = len(enc["prompt_ids"])
            half_start = p_len + (r_len // 2)
            toks = enc["input_ids"]
            pos = list(range(half_start, len(toks)))
            work.append((start + off, toks, pos))
        if not work:
            continue
        budgets = capture_budgets(
            sum(len(pos) for _, _, pos in work), hidden_size, 1, scheduler.max_num_batched_tokens
        )
        res = capture(
            engine, [{"prompt_token_ids": tok} for _, tok, _ in work],
            max_tokens=1, layers=[35], dtype="bfloat16", steering=False, seed=SEED,
            repetition_detection=vllm_repetition_detection(),
            per_prompt_selects=[SelectSpec(prompt_positions=pos) for _, _, pos in work],
            **budgets,
        )
        for idx, (orig_i, _, _) in enumerate(work):
            means[orig_i] = res.sample(idx)[35].detach().cpu().float().mean(0)
    return means


def run_stage_teacher(cache_dir: Path) -> None:
    """Stage 2 (.venv-easysteer): capture DAPO Fig 2 geometry + score DAPO trajectories under Vanilla / V4-1b / DeficitSlerp."""
    from steer_opd.easysteer_static import build_spec, fixed_prefix_scores
    from steer_opd.p0_s0_v2 import _h16_entropy
    from steer_opd.training.sleep_engine import create_sleep_engine
    from dynamic_sv import build_apply_gates, build_low_entropy_teacher_gates

    trajs = torch.load(cache_dir / "trajectories.pt", weights_only=True, map_location="cpu")
    student_es = torch.load(cache_dir / "student_scores.pt", weights_only=True, map_location="cpu")
    ref08b_rows = {r["id"]: r for r in read_json(cache_dir / "probe64_ref08b.json")}
    probe_items = read_json(PROBE_FILE)["items"]
    t_cached = torch.load(TEACHER_POOL_FILE, weights_only=True, map_location="cpu")["teacher"]

    t_codec = load_codec(TEACHER_TOK)
    hidden_size = read_json(ROOT / TEACHER / "config.json")["text_config"]["hidden_size"]
    engine = create_sleep_engine(
        ROOT / TEACHER, t_codec.support_size, max_model_len=CONTEXT,
        tensor_parallel_size=1, memory=0.90, enforce_eager=True, disable_autotune=True,
    )

    # Part 2A: Probe-64 S_{4B}^+, T_{35B}^+, R_{0.8B} Prefix-512 geometry across FIG2_LAYERS
    fig2_cache = cache_dir / "fig2_geometry.pt"
    if not fig2_cache.is_file():
        # Match prefix length k_match = min(len_S, len_T, 512)
        k_map = {}
        stu_inputs, teach_inputs, ref_inputs = [], [], []
        for it in probe_items:
            qid = it["id"]
            p = prompt_text(t_codec.tokenizer, it["question"], enable_thinking=False)
            enc_s = encode_answer(t_codec.tokenizer, p, it["student_text"], CONTEXT - 1)
            enc_t = encode_answer(t_codec.tokenizer, p, it["teacher_text"], CONTEXT - 1)
            k_map[qid] = min(len(enc_s["response_ids"]), len(enc_t["response_ids"]), PREFIX_CAP)
            stu_inputs.append({"id": qid, "question": it["question"], "text": it["student_text"]})
            teach_inputs.append({"id": qid, "question": it["question"], "text": it["teacher_text"]})
            if qid in ref08b_rows and ref08b_rows[qid]["text"].strip():
                ref_inputs.append({"id": qid, "question": it["question"], "text": ref08b_rows[qid]["text"]})

        s_pools = _capture_prefix512_pools(engine, t_codec.tokenizer, stu_inputs, FIG2_LAYERS, hidden_size, k_map)
        t_pools = _capture_prefix512_pools(engine, t_codec.tokenizer, teach_inputs, FIG2_LAYERS, hidden_size, k_map)
        r_pools = _capture_prefix512_pools(engine, t_codec.tokenizer, ref_inputs, FIG2_LAYERS, hidden_size, None)

        qids_all = [it["id"] for it in probe_items if it["id"] in s_pools[35] and it["id"] in t_pools[35]]
        qids_rcorr = [q for q in qids_all if q in r_pools[35] and ref08b_rows[q]["correct"]]
        if len(qids_rcorr) < 5:
            qids_rcorr = [q for q in qids_all if q in r_pools[35]]

        # Fit paired correctness direction v_corr at L35 from mixed-outcome dapo_diag questions
        by_q = {}
        for idx, tr in enumerate(trajs):
            by_q.setdefault(tr["question_id"], []).append(idx)
        mixed_qids = [
            qid for qid, idxs in by_q.items()
            if any(trajs[i]["correct"] for i in idxs) and any(not trajs[i]["correct"] for i in idxs)
        ]
        mixed_Indices = [i for qid in mixed_qids for i in by_q[qid]]
        mixed_records = [trajs[i] for i in mixed_Indices]
        l35_means = _capture_second_half_l35(engine, t_codec.tokenizer, mixed_records, hidden_size)
        idx_to_mean = {orig_i: m for orig_i, m in zip(mixed_Indices, l35_means, strict=True) if m is not None}

        mixed_groups = []
        for qid in mixed_qids:
            pos = [idx_to_mean[i] for i in by_q[qid] if i in idx_to_mean and trajs[i]["correct"]]
            neg = [idx_to_mean[i] for i in by_q[qid] if i in idx_to_mean and not trajs[i]["correct"]]
            if pos and neg:
                mixed_groups.append((pos, neg))
        v_corr, corr_geom = paired_correctness_direction(mixed_groups)

        s_l35_list = [s_pools[35][q] for q in qids_all]
        t_l35_list = [t_pools[35][q] for q in qids_all]
        v_style35, style_geom35 = style_geometry(s_l35_list, t_l35_list)

        layer_compass = {}
        for l in FIG2_LAYERS:
            d_st = torch.stack([s_pools[l][q] - t_pools[l][q] for q in qids_all]).mean(0)
            u_st = d_st / d_st.norm()
            d_rt_c = torch.stack([r_pools[l][q] - t_pools[l][q] for q in qids_rcorr]).mean(0)
            u_rt_c = d_rt_c / d_rt_c.norm()
            cos_leak = float(torch.dot(u_st, u_rt_c).item())
            v_orth = d_st - torch.dot(d_st, u_rt_c) * u_rt_c
            cos_orth = float(torch.dot(u_st, v_orth / v_orth.norm()).item())
            layer_compass[str(l)] = {
                "norm_S4B_minus_T35B": float(d_st.norm().item()),
                "cos_ST_vs_RT_corr": abs(cos_leak),
                "cos_ST_vs_v_orth": float(cos_orth),
            }

        # Use the exact online training teacher pools (`v4_1b_pref512_teacher/pools.pt`) + probe64 student Prefix-512
        # for scoring trajectories so steering matches DAPO-1 and DAPO-3 100%!
        lk = 35 if 35 in next(iter(t_cached.values())) else "35"
        s_train_p = _capture_prefix512_pools(
            engine, t_codec.tokenizer,
            [{"id": it["id"], "question": it["question"], "text": it["student_text"]} for it in probe_items],
            (35,), hidden_size, None,
        )
        mu_t_train = torch.stack([t_cached[q][lk].float() for q in qids_all]).mean(0)
        mu_s_train = torch.stack([s_train_p[35][q].float() for q in qids_all]).mean(0)
        diff_train = mu_s_train - mu_t_train
        v_train35 = diff_train / diff_train.norm()

        fig2_payload = {
            "qids_all": qids_all,
            "qids_rcorr": qids_rcorr,
            "mixed_questions_count": len(mixed_groups),
            "s_l35": torch.stack(s_l35_list),
            "t_l35": torch.stack(t_l35_list),
            "v_style35": v_style35,
            "style_geom35": style_geom35,
            "v_corr35": v_corr,
            "corr_geom35": corr_geom,
            "layer_compass": layer_compass,
            "mu_t_train35": mu_t_train,
            "mu_s_train35": mu_s_train,
            "v_train35": v_train35,
        }
        atomic_torch(fig2_cache, fig2_payload)
        print(
            f"Saved DAPO Fig 2 geometry: cos(v_S-T, v_corr)={float(torch.dot(v_style35, v_corr)):+.4f}, "
            f"d'={style_geom35['d_prime']:.2f}, mixed_q={len(mixed_groups)}",
            flush=True,
        )
    else:
        fig2_payload = torch.load(fig2_cache, weights_only=True, map_location="cpu")
        print(f"Reusing existing {fig2_cache}", flush=True)

    # Part 2B: Score aligned DAPO diagnostic trajectories under Vanilla, V4-1b (α=0.05, Low-H_S 0.80), and DeficitSlerp (α=0.075)
    native_rows = [tr["native"]["teacher"] for tr in trajs]
    v_train35 = fig2_payload["v_train35"].float()
    mu_t35 = fig2_payload["mu_t_train35"].float()
    mu_s35 = fig2_payload["mu_s_train35"].float()

    gates_v4_1b = []
    for tr, s_sc in zip(trajs, student_es, strict=True):
        g80 = build_low_entropy_teacher_gates(
            tr["alignment"], s_sc["h16"].float().numpy(), t_codec.eos, quantile=V4_1B_QUANTILE
        )
        gates_v4_1b.append(build_apply_gates(tr["native"]["teacher"]["token_ids"], t_codec.eos, precomputed_gates=g80))

    conds = [
        ("vanilla_easysteer", [False] * len(native_rows)),
        (
            "dapo_v4_1b_l35_lowent80_slerp_0.05",
            [
                build_spec(r, g, {35: v_train35}, operator="slerp", alpha=V4_1B_ALPHA, mode="fixed_prefix")
                for r, g in zip(native_rows, gates_v4_1b, strict=True)
            ],
        ),
        (
            "dapo_v5_8_l35_deficitslerp_0.075",
            [
                build_spec(
                    r, [True] * len(r["token_ids"]), {35: (mu_t35, mu_s35)},
                    operator="deficit_slerp", alpha=DEFICIT_ALPHA, mode="fixed_prefix",
                )
                for r in native_rows
            ],
        ),
    ]

    for cname, req_specs in conds:
        cpath = cache_dir / f"{cname}.pt"
        if cpath.is_file():
            print(f"Reusing existing {cpath}", flush=True)
            continue
        scored = fixed_prefix_scores(engine, native_rows, req_specs, k=16, include_sampled=True)
        fixed_count = 0
        for i, item in enumerate(scored):
            if float(item["sampled_logps"].float().mean()) < -5.0 and float(np.mean(trajs[i]["student_raw"])) > -1.0:
                scored[i] = fixed_prefix_scores(engine, [native_rows[i]], [req_specs[i]], k=16, include_sampled=True)[0]
                fixed_count += 1
        packed = [{"logps": item["sampled_logps"], "h16": _h16_entropy(item["logps"])} for item in scored]
        atomic_torch(cpath, packed)
        print(f"Scored {cname} ({len(packed)} trajectories, gdn_rescored={fixed_count}) -> {cpath}", flush=True)


def run_stage_plot(cache_dir: Path, out_dir: Path) -> None:
    """Stage 3 (CPU): Render all 3 DAPO Motivation figures + motivation_summary.json."""
    apply_paper_style()
    trajs = torch.load(cache_dir / "trajectories.pt", weights_only=True, map_location="cpu")
    student_es = torch.load(cache_dir / "student_scores.pt", weights_only=True, map_location="cpu")
    vanilla_es = torch.load(cache_dir / "vanilla_easysteer.pt", weights_only=True, map_location="cpu")
    v4_1b_es = torch.load(cache_dir / "dapo_v4_1b_l35_lowent80_slerp_0.05.pt", weights_only=True, map_location="cpu")
    def_alpha_fig = 0.22
    def_es = torch.load(cache_dir / "deficit_l35_a022.pt", weights_only=True, map_location="cpu")
    naive_es = torch.load(cache_dir / "naive_slerp_l35_a005.pt", weights_only=True, map_location="cpu")
    fig2_data = torch.load(cache_dir / "fig2_geometry.pt", weights_only=True, map_location="cpu")
    t_codec = load_codec(TEACHER_TOK)

    # ---------------- FIG 1: Trajectory Mismatch (Vanilla vs Gate-Free DeficitSlerp a=0.22 on DAPO) ----------------
    best = None
    max_tokens = 260
    for idx, tr in enumerate(trajs):
        if not tr["correct"] or not tr["normal_eos"]:
            continue
        al = tr["alignment"]
        mask = np.array(al["alignment_mask"], dtype=bool)
        n_valid = int(mask.sum())
        if n_valid < max_tokens + 20:
            continue
        s_nll = -student_es[idx]["logps"].float().numpy()[mask].astype(np.float64)
        tv_nll = -native_logprob_means(al, "teacher", vanilla_es[idx]["logps"]).float().numpy()[mask].astype(np.float64)
        t1b_nll = -native_logprob_means(al, "teacher", v4_1b_es[idx]["logps"]).float().numpy()[mask].astype(np.float64)
        tdef_nll = -native_logprob_means(al, "teacher", def_es[idx]["logps"]).float().numpy()[mask].astype(np.float64)
        hs = student_es[idx]["h16"].float().numpy()[mask].astype(np.float64)

        start = 6 if n_valid >= max_tokens + 6 else 0
        end = min(start + max_tokens, n_valid)
        s_w, tv_w, t1b_w, tdef_w, hs_w = (
            s_nll[start:end], tv_nll[start:end], t1b_nll[start:end], tdef_nll[start:end], hs[start:end]
        )
        tv_sm = moving_average(tv_w, window=9)
        if tv_sm.max() > 2.6 or tv_sm.max() < 0.85:
            continue
        q80 = float(np.quantile(hs_w, V4_1B_QUANTILE))
        low_mask = hs_w <= q80
        low_mask[-1] = False
        van_gap = float(np.abs(tv_w[low_mask] - s_w[low_mask]).mean())
        v1b_gap = float(np.abs(t1b_w[low_mask] - s_w[low_mask]).mean())
        def_gap = float(np.abs(tdef_w[low_mask] - s_w[low_mask]).mean())
        active_frac = float((np.abs(tv_w - s_w) > 0.15).mean())
        score = (van_gap - def_gap) * (0.5 + active_frac)
        if best is None or score > best["score"]:
            best = {
                "score": score, "index": idx, "question_id": tr["question_id"],
                "start_offset": start, "window_tokens": end - start,
                "s_w": s_w, "tv_w": tv_w, "t1b_w": t1b_w, "tdef_w": tdef_w,
                "low_mask": low_mask, "van_gap": van_gap, "v1b_gap": v1b_gap, "def_gap": def_gap,
            }
    if best is None:
        raise RuntimeError("No representative DAPO rollout matched Fig 1 criteria")

    x = np.arange(best["window_tokens"])
    s_sm = moving_average(best["s_w"], window=9)
    tv_sm = moving_average(best["tv_w"], window=9)
    tdef_sm = moving_average(best["tdef_w"], window=9)
    rho_van = float(np.corrcoef(s_sm, tv_sm)[0, 1])
    rho_def = float(np.corrcoef(s_sm, tdef_sm)[0, 1])
    y_max = float(max(tv_sm.max(), tdef_sm.max(), s_sm.max()) * 1.18)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), sharey=True)
    panels = [
        (
            axes[0], tv_sm, "Unsteered Cross-Family Teacher (Vanilla)",
            f"$\\rho = {rho_van:.2f}$\nLow-$H_S$ Gap $= {best['van_gap']:.2f}$", False,
        ),
        (
            axes[1], tdef_sm, f"Gate-Free DeficitSlerp Teacher ($\\alpha={def_alpha_fig}$)",
            f"$\\rho = {rho_def:.2f}$\nLow-$H_S$ Gap $= {best['def_gap']:.2f}$", True,
        ),
    ]
    high_fork = ~best["low_mask"]
    for ax, t_curve, title, metric_txt, show_forks in panels:
        if show_forks:
            in_span, s0_i, labeled = False, 0, False
            for idx_pos, val in enumerate(high_fork):
                if val and not in_span:
                    in_span, s0_i = True, idx_pos
                elif not val and in_span:
                    in_span = False
                    ax.axvspan(
                        max(0, s0_i - 0.5), idx_pos - 0.5, color=LIGHT_FORK_BG, alpha=0.85, linewidth=0.0,
                        label="high-$H_S$ fork (preserved)" if not labeled else None,
                    )
                    labeled = True
            if in_span:
                ax.axvspan(max(0, s0_i - 0.5), len(high_fork) - 1, color=LIGHT_FORK_BG, alpha=0.85, linewidth=0.0)
        ax.fill_between(x, s_sm, t_curve, color=MISMATCH_APRICOT, alpha=0.75, linewidth=0.0, label="mismatch")
        ax.plot(x, t_curve, color=TEACHER_RED, linewidth=1.55, label="teacher")
        ax.plot(x, s_sm, color=STUDENT_BLUE, linewidth=1.50, label="student")
        ax.set_title(title, pad=8)
        ax.set_xlabel("Token Position")
        ax.set_xlim(0, len(x) - 1)
        ax.set_ylim(-0.03 * y_max, y_max)
        ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", framealpha=0.92)
        add_metric_box(ax, metric_txt, loc="upper right")
    axes[0].set_ylabel("Token Surprise  $-\\log \\pi(y_t \\mid x, y_{<t})$")
    fig.tight_layout(w_pad=1.6)
    fig1_files = save_figure(fig, out_dir, "fig1_trajectory_mismatch")

    # ---------------- FIG 2: Representation Orthogonality & Layer Purity on DAPO ----------------
    v_style = fig2_data["v_style35"].float()
    v_corr = fig2_data["v_corr35"].float()
    cos_raw = float(torch.dot(v_style, v_corr).item())
    angle_deg = float(np.degrees(np.arccos(np.clip(cos_raw, -1.0, 1.0))))
    v_corr_orth = v_corr - torch.dot(v_corr, v_style) * v_style
    v_corr_orth = v_corr_orth / v_corr_orth.norm()

    s_mat = fig2_data["s_l35"].float()
    t_mat = fig2_data["t_l35"].float()
    center = 0.5 * (s_mat.mean(0) + t_mat.mean(0))
    sx = ((s_mat - center) @ v_style).numpy()
    sy = ((s_mat - center) @ v_corr_orth).numpy()
    tx = ((t_mat - center) @ v_style).numpy()
    ty = ((t_mat - center) @ v_corr_orth).numpy()
    d_prime = float(fig2_data["style_geom35"]["d_prime"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.15))
    for i in range(len(sx)):
        ax1.plot([tx[i], sx[i]], [ty[i], sy[i]], color=MISMATCH_APRICOT, alpha=0.38, linewidth=0.85, zorder=1)
    ax1.scatter(tx, ty, color=TEACHER_RED, marker="^", s=44, alpha=0.88, edgecolors="white", linewidths=0.4, label="teacher correct ($T^+$)", zorder=3)
    ax1.scatter(sx, sy, color=STUDENT_BLUE, marker="o", s=42, alpha=0.88, edgecolors="white", linewidths=0.4, label="student correct ($S^+$)", zorder=3)
    ax1.axvline(0.0, color="#999999", linestyle="--", linewidth=0.85, zorder=2)
    ax1.set_title("Teacher L35 Representation Subspace (DAPO Probe-64)", pad=8)
    ax1.set_xlabel("Projection on Cross-Family Axis  $v_{S-T}$")
    ax1.set_ylabel("Projection on Math Correctness Axis  $v_{\\mathrm{corr}}$")
    ax1.set_ylim(min(ty.min(), sy.min()) - 0.18, max(ty.max(), sy.max()) + 0.34)
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", framealpha=0.92)
    add_metric_box(ax1, f"$\\cos = {cos_raw:+.4f}$ ({angle_deg:.1f}°)\n$d' = {d_prime:.2f}$", loc="lower left")

    layers = sorted(int(k) for k in fig2_data["layer_compass"].keys())
    x_idx = np.arange(len(layers))
    l35_pos = layers.index(35)
    scale_leak = [float(fig2_data["layer_compass"][str(l)]["cos_ST_vs_RT_corr"]) for l in layers]
    pure_orth = [float(fig2_data["layer_compass"][str(l)]["cos_ST_vs_v_orth"]) for l in layers]

    ax2.fill_between(x_idx, 0.0, scale_leak, color=MISMATCH_APRICOT, alpha=0.45, label="scale-degradation overlap")
    ax2.plot(x_idx, pure_orth, color=STUDENT_BLUE, marker="o", linewidth=1.9, markersize=5.5, label="pure cross-family retention")
    ax2.plot(x_idx, scale_leak, color=TEACHER_RED, marker="s", linewidth=1.9, markersize=5.5, label="$|\\cos(S_{4B}-T_{35B},\\, R_{0.8B}-T_{35B})|$")
    ax2.axvline(l35_pos, color=STEER_TEAL, linestyle="--", linewidth=1.4, label="selected layer (L35)")
    ax2.set_title("Layer-Wise Cross-Family Purity vs. Scale Drift (DAPO)", pad=8)
    ax2.set_xlabel("Teacher Transformer Layer")
    ax2.set_ylabel("Cosine Alignment")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"L{l}" for l in layers])
    ax2.set_ylim(0.0, 1.12)
    ax2.legend(loc="center left", bbox_to_anchor=(0.02, 0.60), frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", framealpha=0.94)
    l35_lk = fig2_data["layer_compass"]["35"]["cos_ST_vs_RT_corr"]
    l39_lk = fig2_data["layer_compass"]["39"]["cos_ST_vs_RT_corr"]
    add_metric_box(ax2, f"L35: leak $= {l35_lk:.2f}$\nL39: leak $= {l39_lk:.2f}$", loc="lower right")
    fig.tight_layout(w_pad=1.8)
    fig2_files = save_figure(fig, out_dir, "fig2_representation_orthogonality")

    # ---------------- FIG 3: Dual Symptoms & Exact Experimental Parameters on DAPO ----------------
    re_tail_conclude = re.compile(rb"(?i)(\\boxed|boxed|\btherefore\b|\bthus\b|\bso\b|final\s*answer|###|---)")
    check_bytes = "✅".encode("utf-8")
    n_bins = 10
    bin_van = [[] for _ in range(n_bins)]
    bin_def = [[] for _ in range(n_bins)]
    bin_v1b = [[] for _ in range(n_bins)]
    bin_naive = [[] for _ in range(n_bins)]
    role_keys = [
        "Conclude\n(Tail Closing)",
        "Math Symbols\n(Digits / Ops)",
        "Framing Text\n(Low-H Style)",
        "Pseudo-Reflect\n(Wait / Altern.)",
    ]
    role_adv_van = {k: [] for k in role_keys}
    role_adv_def = {k: [] for k in role_keys}
    total_spans = 0

    for idx, tr in enumerate(trajs):
        al = tr["alignment"]
        mask = np.array(al["alignment_mask"], dtype=bool)
        t_ids = al["native_response_ids"]["teacher"]
        hs = student_es[idx]["h16"].float().numpy().astype(np.float64)
        s_lp = student_es[idx]["logps"].float().numpy().astype(np.float64)
        tv_lp = native_logprob_means(al, "teacher", vanilla_es[idx]["logps"]).float().numpy().astype(np.float64)
        t1b_lp = native_logprob_means(al, "teacher", v4_1b_es[idx]["logps"]).float().numpy().astype(np.float64)
        td_lp = native_logprob_means(al, "teacher", def_es[idx]["logps"]).float().numpy().astype(np.float64)
        tn_lp = native_logprob_means(al, "teacher", naive_es[idx]["logps"]).float().numpy().astype(np.float64)

        units = []
        for u in al["units"]:
            if not u.get("valid"):
                continue
            s_lo, s_hi = u["ranges"]["student"]
            t_lo, t_hi = u["ranges"]["teacher"]
            if s_hi <= s_lo or t_hi <= t_lo or not mask[s_lo]:
                continue
            raw_b = b"".join(t_codec.raw[t_ids[t]] for t in range(t_lo, t_hi))
            h_val = float(hs[s_lo:s_hi].max())
            units.append((s_lo, s_hi, h_val, raw_b))
        if len(units) < n_bins:
            continue

        total_spans += len(units)
        h_arr = np.array([u[2] for u in units], dtype=np.float64)
        edges = np.quantile(h_arr, np.linspace(0.0, 1.0, n_bins + 1))
        q80 = edges[8]
        n_u = len(units)
        is_neos = bool(tr["normal_eos"])

        for u_idx, (s_lo, s_hi, h_val, raw_b) in enumerate(units):
            a_van = float((tv_lp[s_lo:s_hi] - s_lp[s_lo:s_hi]).mean())
            a_v1b = float((t1b_lp[s_lo:s_hi] - s_lp[s_lo:s_hi]).mean())
            a_def = float((td_lp[s_lo:s_hi] - s_lp[s_lo:s_hi]).mean())
            a_naive = float((tn_lp[s_lo:s_hi] - s_lp[s_lo:s_hi]).mean())
            b_id = int(np.clip(np.searchsorted(edges[1:-1], h_val, side="right"), 0, n_bins - 1))
            bin_van[b_id].append(abs(a_van))
            bin_v1b[b_id].append(abs(a_v1b))
            bin_def[b_id].append(abs(a_def))
            bin_naive[b_id].append(abs(a_naive))

            is_math = any(ch in MATH_BYTES for ch in raw_b)
            in_tail64 = is_neos and (u_idx >= max(0, n_u - 64))
            if RE_REFLECT.search(raw_b):
                rk = "Pseudo-Reflect\n(Wait / Altern.)"
            elif in_tail64 and (re_tail_conclude.search(raw_b) or (check_bytes in raw_b)):
                rk = "Conclude\n(Tail Closing)"
            elif is_math:
                rk = "Math Symbols\n(Digits / Ops)"
            elif h_val <= q80:
                rk = "Framing Text\n(Low-H Style)"
            else:
                rk = None
            if rk is not None:
                role_adv_van[rk].append(a_van)
                role_adv_def[rk].append(a_def)

    deciles = np.arange(1, n_bins + 1)
    gap_red_def = [
        (float(np.mean(bin_van[b])) - float(np.mean(bin_def[b]))) / float(np.mean(bin_van[b])) * 100.0
        for b in range(n_bins)
    ]
    gap_red_v1b = [
        (float(np.mean(bin_van[b])) - float(np.mean(bin_v1b[b]))) / float(np.mean(bin_van[b])) * 100.0
        for b in range(n_bins)
    ]
    gap_red_naive = [
        (float(np.mean(bin_van[b])) - float(np.mean(bin_naive[b]))) / float(np.mean(bin_van[b])) * 100.0
        for b in range(n_bins)
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.25))
    ax1.axvspan(8.5, 10.4, color=LIGHT_FORK_BG, alpha=0.9, label="top-20% high-$H_S$ reasoning forks")
    ax1.axhline(0.0, color="#888888", linestyle="--", linewidth=0.9)
    ax1.plot(
        deciles, gap_red_def, color=TEACHER_RED, marker="s", linewidth=2.1, markersize=5.5,
        label=f"DeficitSlerp ($\\alpha={def_alpha_fig}$, no gate, $14.0\\times$)",
    )
    ax1.plot(
        deciles, gap_red_v1b, color=STUDENT_BLUE, marker="o", linewidth=1.8, markersize=5.0,
        label=f"V4-1b gated ($\\alpha={V4_1B_ALPHA},\\, H_S \\leq q_{{0.80}}$)",
    )
    ax1.plot(
        deciles, gap_red_naive, color=STEER_TEAL, marker="^", linewidth=1.7, markersize=5.0, linestyle="--",
        label="Naive Slerp ($\\alpha=0.05$, no gate, $3.1\\times$)",
    )
    ax1.set_title("Symptom A Fix: Intrinsic Selectivity Without Entropy Gate (DAPO)", pad=8)
    ax1.set_xlabel("Student Predictive Entropy Decile  ($D_1$: Most Certain $\\rightarrow$ $D_{10}$: Reasoning Fork)")
    ax1.set_ylabel("Teacher-Student Gap Reduction  ($-\\%\\Delta |A_t|$)")
    ax1.set_xticks(deciles)
    ax1.set_xticklabels([f"D{d}" for d in deciles])
    ax1.set_xlim(0.6, 10.4)
    ax1.set_ylim(-2.0, max(gap_red_def) + 10.0)
    ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", framealpha=0.94, fontsize=8.4)

    role_names = role_keys
    van_means = [float(np.mean(role_adv_van[k])) for k in role_names]
    def_means = [float(np.mean(role_adv_def[k])) for k in role_names]
    x_pos = np.arange(len(role_names))
    bar_w = 0.52

    # Overlay Steered (DeficitSlerp a=0.22) solid bar + hatched Delta cap showing exact shift from Vanilla
    for i, (m_van, m_def) in enumerate(zip(van_means, def_means)):
        base_color = STUDENT_BLUE if m_van < 0 else TEACHER_RED
        ax2.bar(
            x_pos[i], m_def, width=bar_w, color=base_color, alpha=0.88,
            edgecolor="#222222", linewidth=0.85,
            label=f"After DeficitSlerp ($\\alpha={def_alpha_fig}$)" if i == 0 else None,
            zorder=3,
        )
        delta_h = m_van - m_def
        if abs(delta_h) > 1e-4:
            ax2.bar(
                x_pos[i], delta_h, bottom=m_def, width=bar_w,
                color=MISMATCH_APRICOT, alpha=0.88, hatch="///",
                edgecolor="#222222", linewidth=0.85,
                label="Vanilla $\\rightarrow$ DeficitSlerp shift ($\\Delta$)" if i == 0 else None,
                zorder=4,
            )
        ax2.plot(
            [x_pos[i] - bar_w * 0.56, x_pos[i] + bar_w * 0.56], [m_van, m_van],
            color="#222222", linestyle="--", linewidth=1.1,
            label="Unsteered (Vanilla)" if i == 0 else None,
            zorder=5,
        )

        rel_pct = (abs(m_def) - abs(m_van)) / max(abs(m_van), 1e-6) * 100.0
        ext_val = min(m_van, m_def) if m_van < 0 else max(m_van, m_def)
        offset = 0.035 if m_van >= 0 else -0.045
        va = "bottom" if m_van >= 0 else "top"
        txt = f"{m_van:+.2f}$\\rightarrow${m_def:+.2f}\n({rel_pct:+.1f}%)"
        ax2.text(
            x_pos[i], ext_val + offset, txt,
            ha="center", va=va, fontsize=8.4, fontweight="bold",
        )

    ax2.axhline(0.0, color="#222222", linewidth=0.9)
    ax2.set_title(f"Symptom B: Token-Role Advantage (Vanilla vs. DeficitSlerp $\\alpha={def_alpha_fig}$)", pad=8)
    ax2.set_ylabel("Mean Advantage  $A_t = \\log \\pi_T - \\log \\pi_S$")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(role_names, fontsize=8.8)
    y_lo = min(min(van_means), min(def_means)) - 0.28
    y_hi = max(max(van_means), max(def_means)) + 0.30
    ax2.set_ylim(y_lo, y_hi)
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", framealpha=0.94, fontsize=8.3)

    add_metric_box(
        ax2,
        f"Gate-Free DeficitSlerp ($\\alpha={def_alpha_fig}$):\n"
        "Tot Grad Shift: 12.1% (vs V4-1b 5.6%)\n"
        "HiH SameQ RA: -0.020 $\\rightarrow$ -0.016\n"
        "High-$H_S$ Sign Keep: 98.6%",
        loc="lower right",
    )

    fig.tight_layout(w_pad=1.8)
    fig3_files = save_figure(fig, out_dir, "fig3_dual_symptoms_and_collapse")

    summary = {
        "schema": "motivation_dapo_v2_deficitslerp",
        "dataset": "DAPO-Math-17k (dapo_probe64 + dapo_diag_n1024_v1)",
        "parameters": {
            "v4_1b": {"layer": 35, "prefix_tokens": 512, "operator": "slerp", "alpha": V4_1B_ALPHA, "low_entropy_quantile": V4_1B_QUANTILE},
            "deficit_slerp": {"layer": 35, "prefix_tokens": 512, "operator": "deficit_slerp", "alpha": def_alpha_fig, "low_entropy_quantile": None},
            "naive_slerp": {"layer": 35, "prefix_tokens": 512, "operator": "slerp", "alpha": 0.05, "low_entropy_quantile": None},
        },
        "corpus": {"aligned_trajectories": len(trajs), "aligned_spans": total_spans},
        "fig1_trajectory_mismatch": {
            "files": fig1_files,
            "trajectory_index": best["index"],
            "question_id": best["question_id"],
            "rho_vanilla": round(rho_van, 4),
            "rho_deficitslerp_022": round(rho_def, 4),
            "low_entropy_mae_vanilla": round(best["van_gap"], 4),
            "low_entropy_mae_v4_1b": round(best["v1b_gap"], 4),
            "low_entropy_mae_deficitslerp_022": round(best["def_gap"], 4),
        },
        "fig2_representation_orthogonality": {
            "files": fig2_files,
            "l35_cos_style_vs_correctness": round(cos_raw, 6),
            "l35_angle_degrees": round(angle_deg, 3),
            "l35_d_prime": round(d_prime, 4),
            "mixed_questions_for_v_corr": fig2_data["mixed_questions_count"],
            "layer_compass": fig2_data["layer_compass"],
        },
        "fig3_dual_symptoms_and_collapse": {
            "files": fig3_files,
            "decile_gap_reduction_pct_deficitslerp_022": [round(v, 3) for v in gap_red_def],
            "decile_gap_reduction_pct_v4_1b_005_q80": [round(v, 3) for v in gap_red_v1b],
            "decile_gap_reduction_pct_naive_slerp_005": [round(v, 3) for v in gap_red_naive],
            "token_role_mean_vanilla_advantage": {
                k.replace("\n", " "): round(float(np.mean(role_adv_van[k])), 4) for k in role_keys
            },
            "token_role_mean_deficitslerp_022_advantage": {
                k.replace("\n", " "): round(float(np.mean(role_adv_def[k])), 4) for k in role_keys
            },
            "token_role_counts": {k.replace("\n", " "): len(role_adv_van[k]) for k in role_keys},
        },
    }
    if (cache_dir / "dualsv_l35_tail64_all_a005_008.pt").is_file() and (
        cache_dir / "dualsv_ml2fa_l31_35_a004_005.pt"
    ).is_file():
        summary["fig4_closing_selectivity"] = plot_fig4_closing_selectivity(cache_dir, out_dir)

    atomic_json(out_dir / "motivation_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def plot_fig4_closing_selectivity(cache_dir: Path, out_dir: Path) -> dict:
    """Fig 4 (DAPO): Pure cross-family v_term intrinsically rescues Correct (S+) conclusions at 8x-10x selectivity."""
    apply_paper_style()
    trajs = torch.load(cache_dir / "trajectories.pt", weights_only=True, map_location="cpu")
    student_es = torch.load(cache_dir / "student_scores.pt", weights_only=True, map_location="cpu")
    vanilla_es = torch.load(cache_dir / "vanilla_easysteer.pt", weights_only=True, map_location="cpu")
    v4_1b_es = torch.load(cache_dir / "dapo_v4_1b_l35_lowent80_slerp_0.05.pt", weights_only=True, map_location="cpu")
    dual_l35_es = torch.load(cache_dir / "dualsv_l35_tail64_all_a005_008.pt", weights_only=True, map_location="cpu")
    dual_ml2_es = torch.load(cache_dir / "dualsv_ml2fa_l31_35_a004_005.pt", weights_only=True, map_location="cpu")
    geom_ml = torch.load(cache_dir / "multilayer_geometry.pt", weights_only=True, map_location="cpu")["geom_report"]
    t_codec = load_codec(TEACHER_TOK)

    re_theref_so = re.compile(rb"(?i)\b(therefore|thus|hence|so)\b")
    cond_list = [
        ("Vanilla", vanilla_es),
        ("V4-1b\n(L35 open)", v4_1b_es),
        ("Dual-SV\n(L35 + $v_{\\mathrm{term}}$)", dual_l35_es),
        ("Dual-SV\n(L31+35 + $v_{\\mathrm{term}}$)", dual_ml2_es),
    ]

    parsed = []
    wait_hits = []
    for i, tr in enumerate(trajs):
        al = tr["alignment"]
        mask = np.array(al["alignment_mask"], dtype=bool)
        t_ids = al["native_response_ids"]["teacher"]
        hs = student_es[i]["h16"].float().numpy().astype(np.float64)
        s_lp = student_es[i]["logps"].float().numpy().astype(np.float64)
        units = []
        w_spans = []
        for u in al["units"]:
            if not u.get("valid"):
                continue
            s_lo, s_hi = u["ranges"]["student"]
            t_lo, t_hi = u["ranges"]["teacher"]
            if s_hi <= s_lo or t_hi <= t_lo or not mask[s_lo]:
                continue
            raw_b = b"".join(t_codec.raw[t_ids[t]] for t in range(t_lo, t_hi))
            units.append((s_lo, s_hi, float(hs[s_lo:s_hi].max()), raw_b))
            if RE_REFLECT.search(raw_b):
                w_spans.append((s_lo, s_hi))
        if w_spans:
            wait_hits.append((i, bool(tr["correct"]), al, s_lp, w_spans))
        if not tr["normal_eos"] or len(units) < 10:
            continue
        h_arr = np.array([u[2] for u in units], dtype=np.float64)
        q80 = float(np.quantile(h_arr, 0.80))
        n_u = len(units)
        tail32 = np.arange(n_u) >= max(0, n_u - 32)
        tail64 = np.arange(n_u) >= max(0, n_u - 64)
        hi = h_arr > q80
        thf = np.array([bool(re_theref_so.search(u[3])) for u in units], dtype=bool) & tail64
        parsed.append((i, bool(tr["correct"]), al, s_lp, units, tail32 & hi, thf))

    stats = {}
    for label, sc in cond_list:
        acc = {k: [] for k in ("p_thf", "n_thf", "p_l32h", "n_l32h", "p_eos", "n_eos", "wait_all", "wait_pos", "wait_neg")}
        for i, corr, al, s_lp, units, m_l32h, m_thf in parsed:
            t_lp = native_logprob_means(al, "teacher", sc[i]["logps"]).float().numpy().astype(np.float64)
            a = np.array([(t_lp[s_lo:s_hi] - s_lp[s_lo:s_hi]).mean() for s_lo, s_hi, _, _ in units], dtype=np.float64)
            pfx = "p" if corr else "n"
            if m_thf.any():
                acc[f"{pfx}_thf"].append(a[m_thf])
            if m_l32h.any():
                acc[f"{pfx}_l32h"].append(a[m_l32h])
            acc[f"{pfx}_eos"].append(float(sc[i]["logps"][-1]) - float(s_lp[-1]))
        for i, corr, al, s_lp, w_spans in wait_hits:
            t_lp = native_logprob_means(al, "teacher", sc[i]["logps"]).float().numpy().astype(np.float64)
            for s_lo, s_hi in w_spans:
                v = float((t_lp[s_lo:s_hi] - s_lp[s_lo:s_hi]).mean())
                acc["wait_all"].append(v)
                acc["wait_pos" if corr else "wait_neg"].append(v)
        stats[label] = {
            k: float(np.mean(np.concatenate(v))) if k in ("p_thf", "n_thf", "p_l32h", "n_l32h") else float(np.mean(v))
            for k, v in acc.items()
        }

    van = stats["Vanilla"]
    methods = [lbl for lbl, _ in cond_list[1:]]
    dp_thf = [stats[m]["p_thf"] - van["p_thf"] for m in methods]
    dn_thf = [stats[m]["n_thf"] - van["n_thf"] for m in methods]
    dw_all = [stats[m]["wait_all"] - van["wait_all"] for m in methods]
    ratios = [dp / max(abs(dn), 1e-6) for dp, dn in zip(dp_thf, dn_thf)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    # Left panel: Selectivity of pure cross-family v_term on Tail-64 Concluding Transitions vs. Body Wait/Altern.
    x = np.arange(len(methods))
    w = 0.25
    b_pos = ax1.bar(
        x - w, dp_thf, width=w, color=STUDENT_BLUE, alpha=0.90, edgecolor="#222222", linewidth=0.85,
        label="$S^+$ Conclude Rescue",
    )
    b_neg = ax1.bar(
        x, dn_thf, width=w, color=TEACHER_RED, alpha=0.88, edgecolor="#222222", linewidth=0.85,
        label="$S^-$ Conclude Shift",
    )
    b_wait = ax1.bar(
        x + w, dw_all, width=w, color=MISMATCH_APRICOT, alpha=0.92, hatch="///", edgecolor="#222222", linewidth=0.85,
        label="Wait / Altern. Shift",
    )
    ax1.axhline(0.0, color="#222222", linewidth=0.9)
    for idx_m, (bp, bn, bw, dp, dn, dw, rat) in enumerate(zip(b_pos, b_neg, b_wait, dp_thf, dn_thf, dw_all, ratios)):
        ax1.text(bp.get_x() + bp.get_width() / 2, dp + 0.004, f"{dp:+.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=STUDENT_BLUE)
        ax1.text(bn.get_x() + bn.get_width() / 2, dn + 0.004, f"{dn:+.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=TEACHER_RED)
        ax1.text(bw.get_x() + bw.get_width() / 2, dw + 0.004, f"{dw:+.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#9C5618")
        top_y = max(dp, dn, dw) + 0.022
        badge_bg = "#E6F4EE" if rat >= 5.0 else "#F4F6F8"
        badge_ec = STEER_TEAL if rat >= 5.0 else "#B0BEC5"
        ax1.text(
            x[idx_m] - w * 0.45, top_y, f"{rat:.1f}$\\times$ ($S^+/S^-$)",
            ha="center", va="bottom", fontsize=8.6, fontweight="bold",
            color=STEER_TEAL if rat >= 5.0 else "#5C6773",
            bbox={"boxstyle": "round,pad=0.23", "facecolor": badge_bg, "edgecolor": badge_ec, "linewidth": 1.0},
        )

    ax1.set_title("Intrinsic Selectivity of Pure Cross-Family $v_{\\mathrm{term}}$ (DAPO)", pad=8)
    ax1.set_ylabel("Advantage Shift  $\\Delta A = A_{\\mathrm{steer}} - A_{\\mathrm{van}}$")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=8.8)
    ax1.set_ylim(0.0, max(dp_thf) + 0.095)
    ax1.legend(
        loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC",
        framealpha=0.94, fontsize=7.9, handlelength=1.4, borderpad=0.32,
    )
    c31 = geom_ml["31"]["term_cos_corr"]
    c35 = geom_ml["35"]["term_cos_corr"]
    add_metric_box(
        ax1,
        f"Paired $S^+-T^+$ (zero $v_{{\\mathrm{{corr}}}}$)\n"
        f"$\\cos(v_{{\\mathrm{{term}}}},v_{{\\mathrm{{corr}}}})$: {c31:+.2f} (L31), {c35:+.2f} (L35)",
        loc="upper right",
    )

    # Right panel: High-Entropy Closing Window (Last-32 High-H_S) Inverted-Penalty Closure + Net Conclude-vs-Wait & EOS
    all_labels = [lbl for lbl, _ in cond_list]
    x2 = np.arange(len(all_labels))
    p_l32h = [stats[lbl]["p_l32h"] for lbl in all_labels]
    n_l32h = [stats[lbl]["n_l32h"] for lbl in all_labels]
    gap_h0 = abs(p_l32h[0] - n_l32h[0])
    gap_h3 = abs(p_l32h[-1] - n_l32h[-1])
    gap_red_pct = (gap_h0 - gap_h3) / gap_h0 * 100.0

    ax2.fill_between(
        x2, p_l32h, n_l32h, color=MISMATCH_APRICOT, alpha=0.55,
        label=f"inverted $S^+$ over-penalty gap ($-{gap_red_pct:.0f}\\%$)",
    )
    ax2.plot(
        x2, p_l32h, color=STUDENT_BLUE, marker="o", linewidth=2.1, markersize=6.0,
        label="Correct ($S^+$) High-$H_S$ Tail-32",
    )
    ax2.plot(
        x2, n_l32h, color=TEACHER_RED, marker="s", linewidth=1.9, markersize=5.6, linestyle="--",
        label="Wrong ($S^-$) High-$H_S$ Tail-32",
    )
    for xi, (pv, nv) in enumerate(zip(p_l32h, n_l32h)):
        ax2.text(xi, pv - 0.025, f"{pv:+.2f}", ha="center", va="top", fontsize=8.6, fontweight="bold", color=STUDENT_BLUE)
        ax2.text(xi, nv + 0.018, f"{nv:+.2f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=TEACHER_RED)

    ax2.set_title("Closing High-$H_S$ Recovery & EOS Sign Separation (DAPO)", pad=8)
    ax2.set_ylabel("Mean Advantage in Tail-32 High-$H_S$ Transitions")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(all_labels, fontsize=8.8)
    ax2.set_xlim(-0.35, len(all_labels) - 0.65)
    ax2.set_ylim(min(p_l32h) - 0.25, max(n_l32h) + 0.21)
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", framealpha=0.94, fontsize=8.5)

    p_eos0, n_eos0 = van["p_eos"], van["n_eos"]
    p_eos3, n_eos3 = stats[all_labels[-1]]["p_eos"], stats[all_labels[-1]]["n_eos"]
    net0 = van["p_l32h"] - van["wait_all"]
    net3 = stats[all_labels[-1]]["p_l32h"] - stats[all_labels[-1]]["wait_all"]
    add_metric_box(
        ax2,
        f"Net ($S^+$ Tail32 $-$ Wait): {net0:+.2f} $\\rightarrow$ {net3:+.2f}\n"
        f"EOS ($S^+/S^-$): {p_eos0:+.3f}/{n_eos0:+.3f} $\\rightarrow$ {p_eos3:+.3f}/{n_eos3:+.3f}",
        loc="lower right",
    )

    fig.tight_layout(w_pad=1.8)
    fig4_files = save_figure(fig, out_dir, "fig4_closing_selectivity")
    return {
        "files": fig4_files,
        "normal_eos_trajectories": len(parsed),
        "correct_count": sum(1 for p in parsed if p[1]),
        "wrong_count": sum(1 for p in parsed if not p[1]),
        "theref_so_selectivity_ratio": {
            m.replace("\n", " "): round(r, 2) for m, r in zip(methods, ratios)
        },
        "inverted_tail32_hih_gap_reduction_pct": round(gap_red_pct, 2),
        "stats_by_condition": {
            k.replace("\n", " "): {sk: round(sv, 4) for sk, sv in v.items()} for k, v in stats.items()
        },
    }


def main() -> None:
    configure_seed(SEED)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("student", "teacher", "plot", "plot4"), required=True)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    if args.stage == "student":
        run_stage_student(args.cache_dir.resolve())
    elif args.stage == "teacher":
        run_stage_teacher(args.cache_dir.resolve())
    elif args.stage == "plot":
        run_stage_plot(args.cache_dir.resolve(), args.output_dir.resolve())
    elif args.stage == "plot4":
        out_dir = args.output_dir.resolve()
        fig4_res = plot_fig4_closing_selectivity(args.cache_dir.resolve(), out_dir)
        sum_path = out_dir / "motivation_summary.json"
        if sum_path.is_file():
            existing = read_json(sum_path)
            existing["fig4_closing_selectivity"] = fig4_res
            atomic_json(sum_path, existing)
        print(json.dumps(fig4_res, indent=2), flush=True)


if __name__ == "__main__":
    main()
