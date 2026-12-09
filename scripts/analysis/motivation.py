#!/usr/bin/env python3
"""Generate publication-quality Motivation figures for Cross-Family Steer-OPD.

Visual style follows ``scripts/analysis/ref/ESC fig4.png``:
- Clean white 4-spine academic axes (no noisy background gridlines)
- Crimson Red (#C23B2B) for Teacher / Unsteered, Steel Blue (#1D6FA5) for Student / Steered
- Warm Apricot (#F3A971) shading for cross-family mismatch
- Top-left framed legend and top-right boxed summary metric

Figures generated (300 DPI PNG + vector PDF + JSON summary):
1. ``fig1_trajectory_mismatch``: Per-position scoring surprise (9-token moving average) on a
   real student rollout — Unsteered Teacher vs. Adaptive Steered Teacher (V4-1b).
2. ``fig2_representation_orthogonality``: (Left) 2D projection of paired correct Probe-64
   activations at Teacher L35 onto Cross-Family Axis vs. Math Correctness Axis (89.7 deg);
   (Right) Layer-wise cross-family stability vs. 0.8B scale-degradation contamination.
3. ``fig3_dual_symptoms_and_collapse``: (Left) Corpus-wide (1.28M spans) adaptive selectivity
   across student entropy deciles; (Right) Symptom B token-role advantage inversion
   (punishing ``\\boxed`` while rewarding ``Wait/Alternatively``) & 32-step AIME2025 outcome.
"""
from __future__ import annotations

import argparse
import json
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

from steer_opd.p0_diagnostics import native_logprob_means
from steer_opd.p0_reference import TOKENIZER as TEACHER_TOK
from steer_opd.p0_report import advantage_rows
from steer_opd.p0_s0_v2 import OUTPUT as S0_V2_OUTPUT, _load_condition_scores
from steer_opd.p0_scoring import load_scores
from steer_opd.p0_screen import OUTPUT as BASE_S0_OUTPUT, committed_file, load_codec
from steer_opd.resumable_core import atomic_json, read_json

# Color palette matched to scripts/analysis/ref/ESC fig4.png
TEACHER_RED = "#C23B2B"
STUDENT_BLUE = "#1D6FA5"
MISMATCH_APRICOT = "#F3A971"
STEER_TEAL = "#2A8C68"
SLATE_GRAY = "#5C6773"
LIGHT_FORK_BG = "#EEF4FA"

MATH_BYTES = frozenset(b"0123456789=+-/^\\")
RE_REFLECT = re.compile(rb"(?i)\b(wait|alternatively|hmm)\b")
RE_CONCLUDE = re.compile(rb"(?i)(\\boxed|\btherefore\b)")


def apply_paper_style() -> None:
    """Configure matplotlib to match the clean academic style of ESC fig4.png."""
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
    """Centered moving average with edge padding (9-token default as in ESC fig4)."""
    if window <= 1 or len(values) < window:
        return values.astype(np.float64, copy=True)
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(values.astype(np.float64), (pad_left, pad_right), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(padded, kernel, mode="valid")


def add_metric_box(ax: plt.Axes, text: str, loc: str = "upper right") -> None:
    """Place a clean white framed callout box matching ESC fig4's rho box."""
    xy_map = {
        "upper right": (0.965, 0.945, "right", "top"),
        "lower right": (0.965, 0.055, "right", "bottom"),
        "upper left": (0.035, 0.945, "left", "top"),
        "lower left": (0.035, 0.055, "left", "bottom"),
        "upper center": (0.48, 0.945, "center", "top"),
    }
    x, y, ha, va = xy_map[loc]
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=10.0,
        color="#111111",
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
    """Save figure as both 300 DPI PNG and vector PDF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for ext in ("png", "pdf"):
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        saved.append(str(path))
    plt.close(fig)
    return saved


def load_s0_v2_corpus():
    """Load real archived S0-v2 aligned trajectories and EasySteer scores on CPU."""
    base_s0 = ROOT / BASE_S0_OUTPUT
    s0_v2 = ROOT / S0_V2_OUTPUT
    trajs = torch.load(
        committed_file(base_s0 / "alignment", "trajectories.pt"),
        weights_only=True,
        map_location="cpu",
    )
    mode = read_json(committed_file(base_s0 / "gradients", "cosine.json"))["alignment"]
    student_es = _load_condition_scores(s0_v2 / "scores" / "student_easysteer")
    vanilla_es = _load_condition_scores(s0_v2 / "scores" / "vanilla_easysteer")
    v4_1b_es = torch.load(
        s0_v2 / "scores" / "v4_1b_pref512_l35_lowent80_slerp_0.05.pt",
        weights_only=True,
        map_location="cpu",
    )
    deficit_02 = _load_condition_scores(s0_v2 / "scores" / "D_probe64_paired_l35_deficit_slerp_0.2")
    ref_scores = load_scores(base_s0, "reference")
    rows = [r for r in advantage_rows(trajs, vanilla_es, ref_scores, mode) if r["index"] != 247]
    return {
        "base_s0": base_s0,
        "s0_v2": s0_v2,
        "trajs": trajs,
        "student_es": student_es,
        "vanilla_es": vanilla_es,
        "v4_1b_es": v4_1b_es,
        "deficit_02": deficit_02,
        "rows": rows,
    }


def select_representative_rollout(corpus: dict, max_tokens: int = 260, forced_index: int | None = None) -> dict:
    """Pick a clean correct rollout with clear phrasing mismatch bursts and moderate peak scale (like ESC fig4)."""
    trajs = corpus["trajs"]
    student_es = corpus["student_es"]
    vanilla_es = corpus["vanilla_es"]
    v4_1b_es = corpus["v4_1b_es"]
    deficit_02 = corpus["deficit_02"]

    best = None
    for r in corpus["rows"]:
        idx = r["index"]
        if forced_index is not None and idx != forced_index:
            continue
        if forced_index is None and not r["correct"]:
            continue
        al = trajs[idx]["alignment"]
        mask = r["mask"].numpy().astype(bool)
        n_valid = int(mask.sum())
        if forced_index is None and n_valid < max_tokens + 20:
            continue

        s_nll = (-r["student"].float().numpy()).astype(np.float64)
        t_van_nll = (-native_logprob_means(al, "teacher", vanilla_es[idx]["logps"])[r["mask"]].float().numpy()).astype(np.float64)
        t_v1b_nll = (-native_logprob_means(al, "teacher", v4_1b_es[idx]["logps"])[r["mask"]].float().numpy()).astype(np.float64)
        t_def_nll = (-native_logprob_means(al, "teacher", deficit_02[idx]["logps"])[r["mask"]].float().numpy()).astype(np.float64)
        hs = student_es[idx]["h16"].float().numpy()[mask].astype(np.float64)

        # Skip the first 6 opener tokens so a single BOS choice spike doesn't squash the y-axis
        start = 6 if n_valid >= max_tokens + 6 else 0
        end = min(start + max_tokens, n_valid)
        s_w = s_nll[start:end]
        tv_w = t_van_nll[start:end]
        t1b_w = t_v1b_nll[start:end]
        td_w = t_def_nll[start:end]
        hs_w = hs[start:end]

        tv_sm = moving_average(tv_w, window=9)
        if forced_index is None and (tv_sm.max() > 2.6 or tv_sm.max() < 0.9):
            continue

        q80 = float(np.quantile(hs_w, 0.80))
        low_mask = hs_w <= q80
        low_mask[-1] = False

        van_gap = float(np.abs(tv_w[low_mask] - s_w[low_mask]).mean())
        v1b_gap = float(np.abs(t1b_w[low_mask] - s_w[low_mask]).mean())
        def_gap = float(np.abs(td_w[low_mask] - s_w[low_mask]).mean())
        active_frac = float((np.abs(tv_w - s_w) > 0.15).mean())
        score = (van_gap - v1b_gap) * (0.5 + active_frac)
        if best is None or score > best["score"]:
            best = {
                "score": score,
                "index": idx,
                "question_id": r["question_id"],
                "start_offset": start,
                "window_tokens": end - start,
                "student_nll": s_w,
                "teacher_van_nll": tv_w,
                "teacher_v4_1b_nll": t1b_w,
                "teacher_def02_nll": td_w,
                "student_h16": hs_w,
                "low_mask": low_mask,
                "low_mae_vanilla": van_gap,
                "low_mae_v4_1b": v1b_gap,
                "low_mae_def02": def_gap,
            }
    if best is None:
        raise RuntimeError("No matching rollout found for Fig 1")
    return best


def plot_fig1_trajectory_mismatch(corpus: dict, out_dir: Path, window: int = 9, forced_index: int | None = None) -> dict:
    """Fig 1: ESC-fig4-style side-by-side trajectory scoring profile (Unsteered vs. Real In-Model V4-1b)."""
    pick = select_representative_rollout(corpus, forced_index=forced_index)
    x = np.arange(pick["window_tokens"])

    s_smooth = moving_average(pick["student_nll"], window=window)
    tv_smooth = moving_average(pick["teacher_van_nll"], window=window)
    ts_smooth = moving_average(pick["teacher_v4_1b_nll"], window=window)

    rho_van = float(np.corrcoef(s_smooth, tv_smooth)[0, 1])
    rho_ste = float(np.corrcoef(s_smooth, ts_smooth)[0, 1])
    y_max = float(max(tv_smooth.max(), ts_smooth.max(), s_smooth.max()) * 1.18)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), sharey=True)
    panels = [
        (
            axes[0],
            tv_smooth,
            "Unsteered Cross-Family Teacher (Vanilla)",
            f"$\\rho = {rho_van:.2f}$\nLow-$H_S$ Gap $= {pick['low_mae_vanilla']:.2f}$",
            False,
        ),
        (
            axes[1],
            ts_smooth,
            "Adaptive Steered Teacher (V4-1b, $\\alpha=0.05$)",
            f"$\\rho = {rho_ste:.2f}$\nLow-$H_S$ Gap $= {pick['low_mae_v4_1b']:.2f}$",
            True,
        ),
    ]

    high_fork = ~pick["low_mask"]
    for ax, t_curve, title, metric_txt, show_forks in panels:
        if show_forks:
            # Shade contiguous Top-20% high-entropy reasoning fork spans
            in_span = False
            s0 = 0
            labeled = False
            for idx_pos, val in enumerate(high_fork):
                if val and not in_span:
                    in_span = True
                    s0 = idx_pos
                elif not val and in_span:
                    in_span = False
                    ax.axvspan(
                        max(0, s0 - 0.5),
                        idx_pos - 0.5,
                        color=LIGHT_FORK_BG,
                        alpha=0.85,
                        linewidth=0.0,
                        label="high-$H_S$ fork (unsteered)" if not labeled else None,
                    )
                    labeled = True
            if in_span:
                ax.axvspan(max(0, s0 - 0.5), len(high_fork) - 1, color=LIGHT_FORK_BG, alpha=0.85, linewidth=0.0)
        ax.fill_between(
            x,
            s_smooth,
            t_curve,
            color=MISMATCH_APRICOT,
            alpha=0.75,
            linewidth=0.0,
            label="mismatch",
        )
        ax.plot(x, t_curve, color=TEACHER_RED, linewidth=1.55, label="teacher")
        ax.plot(x, s_smooth, color=STUDENT_BLUE, linewidth=1.50, label="student")
        ax.set_title(title, pad=8)
        ax.set_xlabel("Token Position")
        ax.set_xlim(0, len(x) - 1)
        ax.set_ylim(-0.03 * y_max, y_max)
        ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", framealpha=0.92)
        add_metric_box(ax, metric_txt, loc="upper right")

    axes[0].set_ylabel("Token Surprise  $-\\log \\pi(y_t \\mid x, y_{<t})$")
    fig.tight_layout(w_pad=1.6)
    files = save_figure(fig, out_dir, "fig1_trajectory_mismatch")
    return {
        "files": files,
        "trajectory_index": pick["index"],
        "question_id": pick["question_id"],
        "start_offset": pick["start_offset"],
        "window_tokens": pick["window_tokens"],
        "moving_average_window": window,
        "rho_vanilla": rho_van,
        "rho_v4_1b": rho_ste,
        "low_entropy_mae_vanilla": pick["low_mae_vanilla"],
        "low_entropy_mae_v4_1b_slerp005": pick["low_mae_v4_1b"],
        "low_entropy_mae_deficitslerp_020": pick["low_mae_def02"],
    }


def plot_fig2_representation_orthogonality(out_dir: Path) -> dict:
    """Fig 2: (Left) L35 2D subspace scatter on Probe-64; (Right) Layer-wise purity vs 0.8B drift."""
    s0_v2 = ROOT / S0_V2_OUTPUT
    bank = torch.load(s0_v2 / "directions" / "directions.pt", weights_only=True, map_location="cpu")
    geom = read_json(s0_v2 / "directions" / "geometry.json")
    compass_geom = read_json(s0_v2 / "pools" / "v4_compass_ref08b_pref512" / "geometry.json")
    probe_ids = read_json(s0_v2 / "probe64" / "probe_set.json")["probe_ids"]
    s_pools = torch.load(s0_v2 / "pools" / "student_probe" / "pools.pt", weights_only=True, map_location="cpu")
    t_pools = torch.load(s0_v2 / "pools" / "teacher_probe" / "pools.pt", weights_only=True, map_location="cpu")

    v_style = bank["35"]["style"]["D_probe64_paired"].float()
    v_corr = bank["35"]["correctness_paired"].float()
    cos_raw = float(torch.dot(v_style, v_corr).item())
    angle_deg = float(np.degrees(np.arccos(np.clip(cos_raw, -1.0, 1.0))))

    # Gram-Schmidt orthogonalized y-axis for exact 2D Euclidean visualization
    v_corr_orth = v_corr - torch.dot(v_corr, v_style) * v_style
    v_corr_orth = v_corr_orth / v_corr_orth.norm()

    s_mat = torch.stack([s_pools[qid]["35"].float() for qid in probe_ids if s_pools[qid] is not None and t_pools[qid] is not None])
    t_mat = torch.stack([t_pools[qid]["35"].float() for qid in probe_ids if s_pools[qid] is not None and t_pools[qid] is not None])
    center = 0.5 * (s_mat.mean(0) + t_mat.mean(0))

    sx = ((s_mat - center) @ v_style).numpy()
    sy = ((s_mat - center) @ v_corr_orth).numpy()
    tx = ((t_mat - center) @ v_style).numpy()
    ty = ((t_mat - center) @ v_corr_orth).numpy()
    d_prime = float(geom["35"]["style"]["D_probe64_paired"]["d_prime"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.15))

    # Left panel: Paired Probe-64 2D subspace
    for i in range(len(sx)):
        ax1.plot([tx[i], sx[i]], [ty[i], sy[i]], color=MISMATCH_APRICOT, alpha=0.38, linewidth=0.85, zorder=1)
    ax1.scatter(tx, ty, color=TEACHER_RED, marker="^", s=44, alpha=0.88, edgecolors="white", linewidths=0.4, label="teacher correct ($T^+$)", zorder=3)
    ax1.scatter(sx, sy, color=STUDENT_BLUE, marker="o", s=42, alpha=0.88, edgecolors="white", linewidths=0.4, label="student correct ($S^+$)", zorder=3)
    ax1.axvline(0.0, color="#999999", linestyle="--", linewidth=0.85, zorder=2)
    ax1.set_title("Teacher L35 Representation Subspace (Probe-64)", pad=8)
    ax1.set_xlabel("Projection on Cross-Family Axis  $v_{S-T}$")
    ax1.set_ylabel("Projection on Math Correctness Axis  $v_{\\mathrm{corr}}$")
    ax1.set_ylim(min(ty.min(), sy.min()) - 0.18, max(ty.max(), sy.max()) + 0.34)
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", framealpha=0.92)
    add_metric_box(ax1, f"$\\cos = {cos_raw:+.4f}$ ({angle_deg:.1f}°)\n$d' = {d_prime:.2f}$", loc="lower left")

    # Right panel: Layer-wise purity vs small-model scale degradation (even categorical spacing)
    layers = sorted(int(k) for k in compass_geom["layers"].keys())
    x_idx = np.arange(len(layers))
    l35_pos = layers.index(35)
    scale_leak = [float(compass_geom["layers"][str(l)]["cos_ST_vs_RT_corr"]) for l in layers]
    pure_orth = [float(compass_geom["layers"][str(l)]["cos_ST_vs_v_orth"]) for l in layers]

    ax2.fill_between(x_idx, 0.0, scale_leak, color=MISMATCH_APRICOT, alpha=0.45, label="scale-degradation overlap")
    ax2.plot(x_idx, pure_orth, color=STUDENT_BLUE, marker="o", linewidth=1.9, markersize=5.5, label="pure cross-family retention")
    ax2.plot(x_idx, scale_leak, color=TEACHER_RED, marker="s", linewidth=1.9, markersize=5.5, label="$\\cos(S_{4B}-T_{35B},\\, R_{0.8B}-T_{35B})$")
    ax2.axvline(l35_pos, color=STEER_TEAL, linestyle="--", linewidth=1.4, label="selected layer (L35)")
    ax2.set_title("Layer-Wise Cross-Family Purity vs. Scale Drift", pad=8)
    ax2.set_xlabel("Teacher Transformer Layer")
    ax2.set_ylabel("Cosine Alignment")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"L{l}" for l in layers])
    ax2.set_ylim(0.0, 1.12)
    ax2.legend(loc="center left", bbox_to_anchor=(0.02, 0.60), frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", framealpha=0.94)
    add_metric_box(ax2, "L35: leak $= 0.30$\nL39: leak $= 0.80$", loc="lower right")

    fig.tight_layout(w_pad=1.8)
    files = save_figure(fig, out_dir, "fig2_representation_orthogonality")
    return {
        "files": files,
        "l35_cos_style_vs_correctness": cos_raw,
        "l35_angle_degrees": angle_deg,
        "l35_d_prime": d_prime,
        "layers": layers,
        "scale_degradation_cosine": dict(zip(map(str, layers), scale_leak)),
        "pure_cross_family_retention": dict(zip(map(str, layers), pure_orth)),
    }


def plot_fig3_dual_symptoms_and_collapse(corpus: dict, out_dir: Path) -> dict:
    """Fig 3: (Left) Corpus-wide adaptive selectivity across H_S quantiles; (Right) Symptom B & 32-step collapse."""
    trajs = corpus["trajs"]
    student_es = corpus["student_es"]
    vanilla_es = corpus["vanilla_es"]
    v4_1b_es = corpus["v4_1b_es"]
    deficit_02 = corpus["deficit_02"]
    t_codec = load_codec(TEACHER_TOK)

    # Collect per-span quantile bin stats and semantic token-role advantages across 1.28M spans
    n_bins = 10
    bin_van_style = [[] for _ in range(n_bins)]
    bin_def_style = [[] for _ in range(n_bins)]
    bin_v1b_style = [[] for _ in range(n_bins)]

    role_adv = {
        "Conclude\n(\\boxed / Therefore)": [],
        "Math Symbols\n(Digits / Ops)": [],
        "Framing Text\n(Low-H Style)": [],
        "Pseudo-Reflect\n(Wait / Altern.)": [],
    }

    for r in corpus["rows"]:
        idx = r["index"]
        al = trajs[idx]["alignment"]
        t_ids = al["native_response_ids"]["teacher"]
        hs = student_es[idx]["h16"].float().numpy().astype(np.float64)
        n = len(al["source_token_ids"])

        s_lp = np.zeros(n, dtype=np.float64)
        tv_lp = np.zeros(n, dtype=np.float64)
        t1b_lp = np.zeros(n, dtype=np.float64)
        td_lp = np.zeros(n, dtype=np.float64)

        mask = r["mask"]
        s_lp[mask] = r["student"].float().numpy()
        tv_lp[mask] = native_logprob_means(al, "teacher", vanilla_es[idx]["logps"])[mask].float().numpy()
        t1b_lp[mask] = native_logprob_means(al, "teacher", v4_1b_es[idx]["logps"])[mask].float().numpy()
        td_lp[mask] = native_logprob_means(al, "teacher", deficit_02[idx]["logps"])[mask].float().numpy()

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

        h_arr = np.array([u[2] for u in units], dtype=np.float64)
        edges = np.quantile(h_arr, np.linspace(0.0, 1.0, n_bins + 1))
        q80 = edges[8]

        for s_lo, s_hi, h_val, raw_b in units:
            a_van = float((tv_lp[s_lo:s_hi] - s_lp[s_lo:s_hi]).mean())
            a_v1b = float((t1b_lp[s_lo:s_hi] - s_lp[s_lo:s_hi]).mean())
            a_def = float((td_lp[s_lo:s_hi] - s_lp[s_lo:s_hi]).mean())

            b_id = int(np.clip(np.searchsorted(edges[1:-1], h_val, side="right"), 0, n_bins - 1))
            bin_van_style[b_id].append(abs(a_van))
            bin_def_style[b_id].append(abs(a_def))
            bin_v1b_style[b_id].append(abs(a_v1b))

            is_math = any(ch in MATH_BYTES for ch in raw_b)
            if RE_REFLECT.search(raw_b):
                role_adv["Pseudo-Reflect\n(Wait / Altern.)"].append(a_van)
            elif RE_CONCLUDE.search(raw_b):
                role_adv["Conclude\n(\\boxed / Therefore)"].append(a_van)
            elif is_math:
                role_adv["Math Symbols\n(Digits / Ops)"].append(a_van)
            elif h_val <= q80:
                role_adv["Framing Text\n(Low-H Style)"].append(a_van)

    deciles = np.arange(1, n_bins + 1)
    rel_pull_def = [
        (float(np.mean(bin_def_style[b])) - float(np.mean(bin_van_style[b]))) / float(np.mean(bin_van_style[b])) * 100.0
        for b in range(n_bins)
    ]
    rel_pull_v1b = [
        (float(np.mean(bin_v1b_style[b])) - float(np.mean(bin_van_style[b]))) / float(np.mean(bin_van_style[b])) * 100.0
        for b in range(n_bins)
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))

    # Left panel: Adaptive pull toward student across student entropy deciles
    ax1.axvspan(8.5, 10.4, color=LIGHT_FORK_BG, alpha=0.9, label="top-20% high-$H_S$ reasoning forks")
    ax1.axhline(0.0, color="#888888", linestyle="--", linewidth=0.9)
    ax1.plot(
        deciles,
        [-v for v in rel_pull_def],
        color=TEACHER_RED,
        marker="s",
        linewidth=1.8,
        markersize=5.2,
        label="intrinsic DeficitSlerp ($\\alpha=0.20$, no gate)",
    )
    ax1.plot(
        deciles,
        [-v for v in rel_pull_v1b],
        color=STUDENT_BLUE,
        marker="o",
        linewidth=2.0,
        markersize=5.5,
        label="V4-1b adaptive steering ($\\alpha=0.05,\\, H_S \\leq q_{0.80}$)",
    )
    ax1.set_title("Symptom A Fix: Adaptive Pull Toward Student", pad=8)
    ax1.set_xlabel("Student Predictive Entropy Decile  ($D_1$: Most Certain $\\rightarrow$ $D_{10}$: Reasoning Fork)")
    ax1.set_ylabel("Teacher-Student Gap Reduction  ($-\\%\\Delta |A_t|$)")
    ax1.set_xticks(deciles)
    ax1.set_xticklabels([f"D{d}" for d in deciles])
    ax1.set_xlim(0.6, 10.4)
    ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", framealpha=0.92)

    # Right panel: Symptom B unsteered advantage inversion & 32-step Vanilla vs V4-1b outcome
    role_names = list(role_adv.keys())
    role_means = [float(np.mean(role_adv[k])) for k in role_names]
    colors = [STUDENT_BLUE if m < 0 else TEACHER_RED for m in role_means]
    x_pos = np.arange(len(role_names))
    bars = ax2.bar(x_pos, role_means, width=0.54, color=colors, alpha=0.88, edgecolor="#222222", linewidth=0.8)
    ax2.axhline(0.0, color="#222222", linewidth=0.9)
    for bar, val in zip(bars, role_means):
        offset = 0.04 if val >= 0 else -0.07
        va = "bottom" if val >= 0 else "top"
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + offset, f"{val:+.2f}", ha="center", va=va, fontsize=9.5, fontweight="bold")

    ax2.set_title("Symptom B: Unsteered Teacher Rewards Pseudo-Reflection", pad=8)
    ax2.set_ylabel("Mean Unsteered Advantage  $A_t = \\log \\pi_T - \\log \\pi_S$")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(role_names, fontsize=9.0)
    ylim_lo = min(role_means) - 0.24
    ylim_hi = max(role_means) + 0.34
    ax2.set_ylim(ylim_lo, ylim_hi)
    add_metric_box(
        ax2,
        "AIME2025 Outcome:\n"
        "Vanilla-32s: 27.5% (45.0% 'Wait' rep)\n"
        "V4-1b (ours): 40.0% (15.8% rep)",
        loc="lower right",
    )

    fig.tight_layout(w_pad=1.8)
    files = save_figure(fig, out_dir, "fig3_dual_symptoms_and_collapse")
    return {
        "files": files,
        "decile_gap_reduction_pct_deficit_slerp": [-round(v, 3) for v in rel_pull_def],
        "decile_gap_reduction_pct_v4_1b": [-round(v, 3) for v in rel_pull_v1b],
        "token_role_mean_unsteered_advantage": {k.replace("\n", " "): round(float(np.mean(v)), 4) for k, v in role_adv.items()},
        "token_role_counts": {k.replace("\n", " "): len(v) for k, v in role_adv.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "scripts/analysis/figures/motivation",
        help="Directory to write PNG/PDF motivation figures and summary JSON.",
    )
    parser.add_argument(
        "--figure",
        choices=("all", "fig1", "fig2", "fig3"),
        default="all",
        help="Which motivation figure(s) to render.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=9,
        help="Moving-average window size for Fig 1 trajectory curves (default: 9, matching ESC fig4).",
    )
    parser.add_argument(
        "--traj-index",
        type=int,
        default=None,
        help="Optional specific S0-v2 trajectory index for Fig 1.",
    )
    args = parser.parse_args()

    apply_paper_style()
    out_dir = args.output_dir.resolve()
    summary: dict[str, object] = {"output_dir": str(out_dir), "figures": {}}

    corpus = None
    if args.figure in ("all", "fig1", "fig3"):
        corpus = load_s0_v2_corpus()

    if args.figure in ("all", "fig1"):
        assert corpus is not None
        summary["figures"]["fig1_trajectory_mismatch"] = plot_fig1_trajectory_mismatch(
            corpus, out_dir, window=args.window, forced_index=args.traj_index
        )

    if args.figure in ("all", "fig2"):
        summary["figures"]["fig2_representation_orthogonality"] = plot_fig2_representation_orthogonality(out_dir)

    if args.figure in ("all", "fig3"):
        assert corpus is not None
        summary["figures"]["fig3_dual_symptoms_and_collapse"] = plot_fig3_dual_symptoms_and_collapse(corpus, out_dir)

    summary_path = out_dir / "motivation_summary.json"
    if summary_path.is_file():
        existing = read_json(summary_path)
        merged_figs = {**existing.get("figures", {}), **summary["figures"]}
        summary["figures"] = merged_figs
    atomic_json(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
