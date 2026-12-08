#!/usr/bin/env python3
"""Sweep higher Slerp alphas on deep Full-Attn layers (L35, L39) with EasySteer vLLM."""
import json
from pathlib import Path

import torch

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.direction_bank import file_sha256
from steer_opd.easysteer_static import build_spec, fixed_prefix_scores
from steer_opd.experiment_runtime import StageCheckpoint, configure_seed
from steer_opd.p0_diagnostics import metric_inputs, native_logprob_means, summarize_advantages
from steer_opd.p0_reference import CONTEXT, TEACHER, TOKENIZER
from steer_opd.p0_report import MIN_ESC, advantage_rows, gate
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
LAYERS = ('35', '39')
OPERATOR = 'slerp'
SWEEP_ALPHAS = (0.10, 0.15, 0.20, 0.30, 0.40)
ALL_ALPHAS = (0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40)


def main():
    configure_seed(SEED)
    output = ROOT / S0_V2_OUTPUT
    base_s0 = ROOT / BASE_S0_OUTPUT

    trajectory_path = committed_file(base_s0 / 'alignment', 'trajectories.pt')
    bank_path = committed_file(output / 'directions', 'directions.pt')
    geometry_path = committed_file(output / 'directions', 'geometry.json')
    gradient_path = committed_file(base_s0 / 'gradients', 'cosine.json')

    trajectories = torch.load(trajectory_path, weights_only=True, map_location='cpu')
    bank = torch.load(bank_path, weights_only=True, map_location='cpu')
    geometry = read_json(geometry_path)
    mode = read_json(gradient_path)['alignment']
    native_rows = [row['native']['teacher'] for row in trajectories]

    teacher_id = checkpoint_content_id(ROOT / TEACHER)
    codec = load_codec(TOKENIZER)
    codec_id = codec_key(codec)
    base_binding = digest({
        'schema': 'p0_s0_v2_deep_sweep',
        'code': file_sha256(Path(__file__)),
        'trajectories': file_sha256(trajectory_path),
        'bank': file_sha256(bank_path),
        'teacher': teacher_id,
        'codec': codec_id,
        'context': CONTEXT,
    })

    specs = [(_cond_name(VARIANT, layer, OPERATOR, alpha), layer, alpha)
             for layer in LAYERS for alpha in SWEEP_ALPHAS]
    stages = {name: StageCheckpoint(output / 'scores' / name, digest({'base': base_binding, 'cond': name}))
              for name, _, _ in specs}

    pending = [(name, layer, alpha) for name, layer, alpha in specs if not stages[name].load()]
    if pending:
        engine = create_sleep_engine(ROOT / TEACHER, codec.support_size, max_model_len=CONTEXT,
                                     tensor_parallel_size=1, memory=0.90, enforce_eager=True,
                                     disable_autotune=True)
        for idx, (name, layer, alpha) in enumerate(pending, 1):
            vec = {int(layer): bank[layer]['style'][VARIANT]}
            req_specs = [build_spec(r, [True] * len(r['token_ids']), vec,
                                    operator=OPERATOR, alpha=alpha, mode='fixed_prefix')
                         for r in native_rows]
            scored = fixed_prefix_scores(engine, native_rows, req_specs, k=16, include_sampled=True)
            packed = [{'logps': item['sampled_logps'], 'h16': _h16_entropy(item['logps'])} for item in scored]
            path = stages[name].output / 'scores.pt'
            atomic_torch(path, packed)
            stages[name].commit([path], trajectories=len(packed), model_content_id=teacher_id)
            print(f'Deep sweep [{idx}/{len(pending)}] {name} done', flush=True)

    # Summarize full curve 0.02..0.40 for L35 & L39
    vanilla_es = _load_condition_scores(output / 'scores' / 'vanilla_easysteer')
    reference = load_scores(base_s0, 'reference')
    rows = advantage_rows(trajectories, vanilla_es, reference, mode)
    cuts = metric_inputs(rows)

    results = {}
    print('\n=== Deep Full-Attn Slerp Sweep (D_probe64_paired, EasySteer vLLM) ===')
    for layer in LAYERS:
        shape = geometry[layer]['style'][VARIANT]
        geom_ok = (shape.get('d_prime') or 0.) > 0. and shape.get('fraction_positive_cosine', 0.) > 0.5
        for alpha in ALL_ALPHAS:
            name = _cond_name(VARIANT, layer, OPERATOR, alpha)
            controlled = _load_condition_scores(output / 'scores' / name)
            comparisons = []
            for row in rows:
                idx = row['index']
                teacher_lp = native_logprob_means(trajectories[idx]['alignment'], 'teacher',
                                                  controlled[idx]['logps'])
                comparisons.append({
                    **row,
                    'candidate': teacher_lp[row['mask']] - row['student'],
                    'entropy': vanilla_es[idx]['h16'],
                    'controlled_entropy': controlled[idx]['h16'],
                })
            metrics = summarize_advantages(comparisons, cuts)
            verdict = {**gate(metrics), 'esc': metrics.get('esc_median', 0.) >= MIN_ESC, 'geometry': geom_ok}
            verdict['all_pass'] = all(verdict.values())
            results[name] = {'layer': int(layer), 'operator': OPERATOR, 'alpha': alpha,
                             'held_out_metrics': metrics, 'offline_checks': verdict}
            tag = 'PASS' if verdict['all_pass'] else 'FAIL'
            print(f'[{tag}] L{layer} slerp alpha={alpha:4.2f}: '
                  f'style_red={metrics["style_abs_advantage_reduction"]:+.4f} '
                  f'compass_dR={metrics["compass_pearson_increase"]:+.4f} '
                  f'ra={metrics["vanilla_ra_margin"]:+.4f}->{metrics["candidate_ra_margin"]:+.4f} '
                  f'({metrics["ra_margin_increase"]:+.4f}) '
                  f'esc={metrics["esc_median"]:.4f}/{metrics["esc_p10"]:.4f} '
                  f'checks={ {k: v for k, v in verdict.items() if k != "all_pass"} }')

    out_path = output / 'offline_report' / 'deep_sweep.json'
    atomic_json(out_path, results)
    print(f'\nSaved deep sweep report to {out_path}', flush=True)


if __name__ == '__main__':
    main()
