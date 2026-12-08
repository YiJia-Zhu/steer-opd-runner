"""Compare held-out S0 advantages against Vanilla and CompassOPD."""
import argparse
from collections import defaultdict
from pathlib import Path

import torch

from steer_opd.direction_bank import file_sha256
from steer_opd.experiment_runtime import StageCheckpoint
from steer_opd.p0_diagnostics import (auc, metric_inputs, native_activation_means, native_logprob_means,
                                       same_question_auc, style_weights, summarize_advantages)
from steer_opd.p0_scoring import conditions, load_scores
from steer_opd.p0_screen import OUTPUT, committed_file, stage_identity
from steer_opd.resumable_core import ROOT, atomic_json, read_json
from steer_opd.training.p0_protocol import LAYERS


GAMMAS = (.5, 1., 2.)
LAMBDAS = (.1, .25, .5)
MIN_ESC = .95


def advantage_rows(trajectories, vanilla, reference, alignment_mode):
    retained = []
    for index, (row, strong, weak) in enumerate(zip(trajectories, vanilla, reference, strict=True)):
        alignment = row['alignment']
        mask = torch.as_tensor(row['strict'] if alignment_mode == 'strict_1to1' else alignment['alignment_mask'])
        if not mask.any():
            continue
        student = native_logprob_means(alignment, 'student', row['student_raw'])[mask]
        teacher = native_logprob_means(alignment, 'teacher', strong['logps'])[mask]
        weak = native_logprob_means(alignment, 'reference', weak['logps'])[mask]
        # Starting policy and frozen S0 anchor are the same, so the CompassOPD anchor term is zero.
        retained.append({'index': index, 'mask': mask, 'question_id': row['question_id'], 'correct': row['correct'],
            'student': student, 'vanilla': teacher - student, 'compass': teacher - weak, 'bias': weak - student})
    return retained


def adjusted_candidates(rows, trajectories, vanilla, layer, geometry, cuts):
    result = {'2A': {}, '2B': {}, '2A+2B': {}, 'unavailable': {}}
    projections = [vanilla[row['index']]['projections'][layer] for row in rows]

    def compare(candidates):
        matched = [{**row, 'candidate': value} for row, value in zip(rows, candidates, strict=True)]
        return summarize_advantages(matched, cuts)

    standardized = None
    if reason := geometry.get('correctness_unavailable'):
        result['unavailable'].update({'2B': reason, '2A+2B': reason})
    else:
        groups = defaultdict(list)
        for index, row in enumerate(rows):
            groups[row['question_id']].append(index)
        scores = torch.tensor([projection['correctness'] for projection in projections])
        standardized = torch.zeros_like(scores)
        for indices in groups.values():
            values = scores[indices]
            centered = values - values.mean()
            standardized[indices] = centered / centered.square().mean().sqrt().clamp_min(1e-6)
        labels = [row['correct'] for row in rows]
        result['2B'] = {'raw_auc': auc(labels, scores) if len(set(labels)) == 2 else None,
                        'within_question': same_question_auc(labels, standardized, groups.values())}
        for strength in LAMBDAS:
            result['2B'][str(strength)] = {
                'all': compare([row['vanilla'] + strength * score for row, score in zip(rows, standardized, strict=True)]),
                'wrong': compare([row['vanilla'] + (0. if row['correct'] else strength * score)
                                  for row, score in zip(rows, standardized, strict=True)]),
            }

    if reason := geometry.get('style_unavailable'):
        result['unavailable']['2A'] = reason
        result['unavailable'].setdefault('2A+2B', reason)
    else:
        style_scores = [native_activation_means(trajectories[row['index']]['alignment'], projection['style'])[row['mask']]
                        for row, projection in zip(rows, projections, strict=True)]
        for gamma in GAMMAS:
            weights = [style_weights(values, gamma) for values in style_scores]
            weights_all = torch.cat(weights)
            adjusted = [row['vanilla'] * weight for row, weight in zip(rows, weights, strict=True)]
            result['2A'][str(gamma)] = {'weights_mean': float(weights_all.mean()), 'weights_q10_q50_q90':
                torch.quantile(weights_all, torch.tensor([.10, .50, .90])).tolist(), **compare(adjusted)}
            if standardized is not None:
                combined = [value + .25 * score for value, score in zip(adjusted, standardized, strict=True)]
                result['2A+2B'][str(gamma)] = compare(combined)
    return result


def gate(metrics):
    style_ci = metrics['style_abs_advantage_reduction_question_bootstrap_ci95']
    return {'style_denoising': style_ci is not None and style_ci[0] > 0,
            'compass_agreement': (metrics['compass_pearson_increase'] or 0.) > 0.,
            'ra_margin': metrics['ra_margin_increase'] is not None and metrics['ra_margin_increase'] >= 0.}


def summarize(output):
    input_path = committed_file(output / 'alignment', 'trajectories.pt')
    geometry_path = committed_file(output / 'directions', 'geometry.json')
    coverage_path = committed_file(output / 'alignment', 'coverage.json')
    gradient_path = committed_file(output / 'gradients', 'cosine.json')
    gradients, geometry, coverage = map(read_json, (gradient_path, geometry_path, coverage_path))
    mode = gradients['alignment']
    mismatches = coverage['strict_mask_disagreements' if mode == 'strict_1to1' else 'span_mask_disagreements']
    if coverage['eos_mask_disagreements'] or mismatches:
        raise ValueError('Vanilla and CompassOPD did not produce the same S0 training masks')
    trajectories = torch.load(input_path, weights_only=True, map_location='cpu')
    vanilla, reference = load_scores(output, 'vanilla'), load_scores(output, 'reference')
    rows = advantage_rows(trajectories, vanilla, reference, mode)
    cuts = metric_inputs(rows)
    route_one, route_two = {}, {}
    for name, layer, operator, alpha in conditions():
        shape = geometry[layer]
        specification = {'layer': int(layer), 'operator': operator, 'alpha': alpha}
        if reason := shape.get('style_unavailable'):
            route_one[name] = {**specification, 'unavailable': reason, 'offline_checks': {'geometry': False}}
            continue
        controlled = load_scores(output, name)
        if len(controlled) != len(trajectories):
            raise ValueError(f'Controlled scores changed S0 trajectory count: {name}')
        comparisons = []
        for row in rows:
            index = row['index']
            teacher = native_logprob_means(trajectories[index]['alignment'], 'teacher', controlled[index]['logps'])
            comparisons.append({**row, 'candidate': teacher[row['mask']] - row['student'],
                'entropy': vanilla[index]['entropy'], 'controlled_entropy': controlled[index]['entropy']})
        metrics = summarize_advantages(comparisons, cuts)
        verdict = {**gate(metrics), 'esc': metrics.get('esc_median', 0.) >= MIN_ESC,
                   'geometry': (shape['d_prime'] or 0.) > 0. and shape['fraction_positive_cosine'] > .5}
        route_one[name] = {**specification, 'held_out_metrics': metrics, 'offline_checks': verdict}
    for layer in map(str, LAYERS):
        route_two[layer] = adjusted_candidates(rows, trajectories, vanilla, layer, geometry[layer], cuts)
    report = {'schema': 'p0_s0_offline_v1', 'alignment_coverage': coverage, 'gradient_cosine': gradients,
              'alignment': mode, 'geometry': geometry, 'style_ability_quantiles': cuts,
              'retained_questions': len({row['question_id'] for row in rows}), 'retained_trajectories': len(rows),
              'min_median_teacher_esc': MIN_ESC, 'route_one': route_one, 'route_two': route_two}
    report['model_content_ids'] = {'student': gradients['student_content_id'], **{
        role: read_json(output / 'scores' / subdir / 'complete.json')['model_content_id']
        for role, subdir in (('teacher', 'vanilla'), ('reference', 'reference'))}}
    inputs = [input_path, geometry_path, coverage_path, gradient_path]
    available = [name for name, condition in route_one.items() if 'unavailable' not in condition]
    inputs.extend(output / 'scores' / name / 'complete.json' for name in ('vanilla', 'reference', *available))
    stage = StageCheckpoint(output / 'offline_report', stage_identity(stage='offline_report',
        code=file_sha256(Path(__file__)), inputs=[file_sha256(path) for path in inputs]))
    if stage.load():
        return
    path = stage.output / 'metrics.json'
    atomic_json(path, report)
    stage.commit([path], retained_questions=report['retained_questions'], conditions=len(route_one))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=OUTPUT)
    args = parser.parse_args()
    summarize(ROOT / args.output)


if __name__ == '__main__':
    main()
