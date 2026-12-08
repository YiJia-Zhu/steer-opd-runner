"""Question-held-out diagnostics for the two V2 steering routes."""
import numpy as np
import torch


class UnavailableDirection(ValueError):
    """The available trajectories cannot identify a steering direction."""


def unit(vector):
    norm = vector.norm()
    if not torch.isfinite(norm):
        raise ValueError('P0 fitted direction is nonfinite')
    if norm < 1e-8:
        raise UnavailableDirection('Mean displacement is too small to define a direction')
    return vector / norm


def style_geometry(student, teacher):
    """Estimate a paired direction and report leave-one-question-out diagnostics."""
    if len(student) != len(teacher):
        raise ValueError('S0 style fitting requires matching student and teacher pools')
    if len(student) < 3:
        raise UnavailableDirection('Fewer than three eligible teacher/student question pairs')
    student, teacher = torch.stack(student).float(), torch.stack(teacher).float()
    if student.shape != teacher.shape:
        raise ValueError('P0 matched pools must have the same hidden-state width')
    offsets = student - teacher
    direction = unit(offsets.mean(0))
    leave_one_out = offsets.sum(0) - offsets
    independent = leave_one_out.norm(dim=-1) > 1e-8
    if not independent.all():
        raise UnavailableDirection('A leave-one-question-out fit has a degenerate direction')
    leave_one_out = torch.nn.functional.normalize(leave_one_out, dim=-1)
    offset_cosine = (torch.nn.functional.normalize(offsets, dim=-1) * leave_one_out).sum(-1)
    s = (student * leave_one_out).sum(-1)
    t = (teacher * leave_one_out).sum(-1)
    pooled_sd = ((s.var() + t.var()) / 2).sqrt()
    d_prime = (s.mean() - t.mean()) / pooled_sd if pooled_sd > 1e-8 else None
    return direction, {'matched_questions': len(student), 'd_prime': float(d_prime) if d_prime is not None else None,
                       'leave_one_out_cosine_mean': float(offset_cosine.mean()),
                       'leave_one_out_cosine_median': float(offset_cosine.median()),
                       'fraction_positive_cosine': float((offset_cosine > 0).float().mean()),
                       'mean_displacement_norm': float(offsets.mean(0).norm())}


def correctness_direction(pools, correct):
    mask = torch.as_tensor(correct, dtype=torch.bool)
    if len(mask) != len(pools):
        raise ValueError('Correctness labels do not match fitted trajectories')
    if not mask.any() or mask.all():
        raise UnavailableDirection('Correctness fitting requires both correct and wrong trajectories')
    vectors = torch.stack(pools).float()
    return unit(vectors[mask].mean(0) - vectors[~mask].mean(0))


def paired_correctness_direction(question_groups):
    """Estimate a correctness direction by averaging within-question (correct - wrong) means."""
    diffs = []
    for positives, negatives in question_groups:
        if positives and negatives:
            diffs.append(torch.stack(positives).float().mean(0) - torch.stack(negatives).float().mean(0))
    if not diffs:
        raise UnavailableDirection('Paired correctness fitting requires at least one mixed question')
    stacked = torch.stack(diffs)
    direction = unit(stacked.mean(0))
    loo_mean = None
    loo_median = None
    frac_pos = None
    if len(diffs) >= 3:
        loo = stacked.sum(0) - stacked
        if (loo.norm(dim=-1) > 1e-8).all():
            loo_norm = torch.nn.functional.normalize(loo, dim=-1)
            cos = (torch.nn.functional.normalize(stacked, dim=-1) * loo_norm).sum(-1)
            loo_mean = float(cos.mean())
            loo_median = float(cos.median())
            frac_pos = float((cos > 0).float().mean())
    return direction, {
        'mixed_questions': len(diffs),
        'leave_one_out_cosine_mean': loo_mean,
        'leave_one_out_cosine_median': loo_median,
        'fraction_positive_cosine': frac_pos,
        'mean_displacement_norm': float(stacked.mean(0).norm()),
    }


def fit_layer_directions(student, teacher, labeled_pools):
    vectors, geometry = {}, {'matched_questions': len(student)}
    try:
        style, measurements = style_geometry(student, teacher)
    except UnavailableDirection as error:
        geometry['style_unavailable'] = str(error)
    else:
        vectors.update(style=style, reference_centroid=torch.stack(teacher).mean(0))
        geometry.update(measurements)
    correct = [label for label, _ in labeled_pools]
    geometry.update(correct_pools=sum(correct), wrong_pools=len(correct) - sum(correct))
    try:
        vectors['correctness'] = correctness_direction([value for _, value in labeled_pools], correct)
    except UnavailableDirection as error:
        geometry['correctness_unavailable'] = str(error)
    return vectors, geometry


def style_weights(projections, gamma):
    """Robust scale per trajectory, retain absolute distance from the reference."""
    magnitude = projections.abs().float()
    if magnitude.ndim != 1 or not len(magnitude) or not torch.isfinite(magnitude).all() or gamma < 0:
        raise ValueError('Style projection needs finite scalar positions and nonnegative strength')
    scale = torch.quantile(magnitude, .75).clamp_min(1e-6)
    return torch.exp(-gamma * magnitude / scale)


def auc(correct, scores):
    """The paired rank definition gives half credit for tied projections."""
    mask = np.asarray(correct, dtype=bool)
    values = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(values).all() or not mask.any() or mask.all():
        raise ValueError('Held-out projection AUC requires finite scores and both outcome classes')
    differences = values[mask, None] - values[~mask]
    return float(np.mean((differences > 0) + .5 * (differences == 0)))


def same_question_auc(correct, scores, groups):
    """Compare correct and wrong rollouts of the same question, weighting each pair equally."""
    labels = np.asarray(correct, dtype=bool)
    values = np.asarray(scores, dtype=np.float64)
    wins, pairs, questions = 0., 0, 0
    for indices in groups:
        group_labels = labels[indices]
        positives = int(group_labels.sum())
        group_pairs = positives * (len(group_labels) - positives)
        if group_pairs:
            wins += group_pairs * auc(group_labels, values[indices])
            pairs += group_pairs
            questions += 1
    return {'auc': wins / pairs if pairs else None, 'mixed_questions': questions, 'correct_wrong_pairs': pairs}


def native_logprob_means(alignment, role, values):
    from steer_opd.training.losses import _span_means

    observed = torch.as_tensor(values, dtype=torch.float32)
    result = torch.zeros(len(alignment['source_token_ids']), dtype=torch.float32)
    return _span_means(alignment, observed, role, result)


def native_activation_means(alignment, native):
    """Average native teacher scalar projections within each common text span."""
    result = torch.zeros(len(alignment['source_token_ids']), dtype=torch.float32)
    for span in alignment['units']:
        if span['valid']:
            start, end = span['ranges']['student']
            lo, hi = span['ranges']['teacher']
            result[start:end] = native[lo:hi].mean()
    return result


def metric_inputs(rows):
    """Define style- and capability-dominated tokens from untreated models only."""
    bias = torch.cat([row['bias'].abs() for row in rows])
    ability = torch.cat([row['compass'].abs() for row in rows])
    if not len(bias) or not torch.isfinite(bias).all() or not torch.isfinite(ability).all():
        raise ValueError('Need finite aligned teacher, reference and student probabilities')
    bias_cut = torch.quantile(bias, .75)
    high_ability = torch.quantile(ability, .75)
    low_ability = torch.quantile(ability, .25)
    return {'bias_q75': float(bias_cut), 'ability_q75': float(high_ability), 'ability_q25': float(low_ability)}


def pearson(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 2:
        return None
    a, b = a - a.mean(), b - b.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / norm) if norm > 0 else None


def summarize_advantages(rows, cuts):
    """Compute style, Compass agreement and correctness margin from fixed trajectories."""
    questions = {}
    entropy_shape = []
    for row in rows:
        candidate, vanilla, compass, bias = (row[k].double() for k in ('candidate', 'vanilla', 'compass', 'bias'))
        style = (bias.abs() >= cuts['bias_q75']) & (compass.abs() <= cuts['ability_q25'])
        ability = compass.abs() >= cuts['ability_q75']
        totals = questions.setdefault(row['question_id'], np.zeros(21, dtype=np.float64))
        totals[:3] += [int(style.sum()), float(vanilla[style].abs().sum()), float(candidate[style].abs().sum())]
        target = compass[ability]
        for start, values in ((3, vanilla[ability]), (9, candidate[ability])):
            totals[start:start + 6] += [len(target), float(target.sum()), float(values.sum()),
                                        float(target.square().sum()), float(values.square().sum()),
                                        float((target * values).sum())]
        start = 15 if row['correct'] else 17
        totals[start:start + 2] += [float(vanilla.mean()), 1]
        totals[19 if row['correct'] else 20] += float(candidate.mean())
        if 'entropy' in row:
            value = pearson(row['entropy'], row['controlled_entropy'])
            if value is not None:
                entropy_shape.append(value)
    if not questions:
        raise ValueError('No aligned trajectories for P0 metrics')

    def corr(moments):
        n, x, y, xx, yy, xy = moments
        den = (n * xx - x * x) * (n * yy - y * y)
        return (n * xy - x * y) / np.sqrt(den) if n > 1 and den > 0 else np.nan

    def effects(values):
        nstyle, style_vanilla, style_candidate = values[:3]
        vanilla_margin = values[15] / values[16] - values[17] / values[18] if min(values[16], values[18]) else np.nan
        candidate_margin = values[19] / values[16] - values[20] / values[18] if min(values[16], values[18]) else np.nan
        vanilla_corr, candidate_corr = corr(values[3:9]), corr(values[9:15])
        return np.array([nstyle, (style_vanilla - style_candidate) / nstyle if nstyle else np.nan,
                         vanilla_corr, candidate_corr, candidate_corr - vanilla_corr,
                         vanilla_margin, candidate_margin, candidate_margin - vanilla_margin])

    values = np.stack(list(questions.values()))
    observed = effects(values.sum(0))
    rng = np.random.default_rng(42)
    bootstrap = np.stack([effects(values[rng.integers(len(values), size=len(values))].sum(0))
                          for _ in range(2000)])
    fields = ('style_tokens', 'style_abs_advantage_reduction', 'vanilla_compass_pearson',
              'candidate_compass_pearson', 'compass_pearson_increase', 'vanilla_ra_margin',
              'candidate_ra_margin', 'ra_margin_increase')
    result = {key: float(value) if np.isfinite(value) else None for key, value in zip(fields, observed, strict=True)}
    for index in (1, 4, 7):
        retained = bootstrap[np.isfinite(bootstrap[:, index]), index]
        result[f'{fields[index]}_question_bootstrap_ci95'] = (
            np.quantile(retained, [.025, .975]).tolist() if len(retained) else None)
    if entropy_shape:
        result.update(esc_trajectory_count=len(entropy_shape), esc_median=float(np.median(entropy_shape)),
                      esc_p10=float(np.quantile(entropy_shape, .10)))
    return result
