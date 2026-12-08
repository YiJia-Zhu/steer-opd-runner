"""Native full-vocabulary S0 scores and frozen-teacher interventions."""
import argparse
from contextlib import contextmanager
from pathlib import Path

import torch

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.direction_bank import file_sha256
from steer_opd.experiment_runtime import StageCheckpoint, configure_seed
from steer_opd.operators import slerp
from steer_opd.p0_diagnostics import native_logprob_means
from steer_opd.p0_reference import TEACHER, TOKENIZER
from steer_opd.p0_screen import OUTPUT, REFERENCE, STUDENT, committed_file, load_codec, stage_identity
from steer_opd.resumable_core import ROOT, atomic_torch, digest, read_json, response_hidden, score_hidden
from steer_opd.training.p0_protocol import LAYERS, SEED


STRENGTHS = (.02, .03, .05)
OPERATORS = ('slerp', 'norm_add')
SCORE_BATCH_SIZE = 16


def conditions():
    for layer in LAYERS:
        for operator in OPERATORS:
            for alpha in STRENGTHS:
                yield f'l{layer}_{operator}_{alpha:g}', str(layer), operator, alpha


def transform(hidden, vector, operator, alpha):
    if operator == 'slerp':
        return slerp(hidden, vector, alpha)
    if operator != 'norm_add':
        raise ValueError(f'Unsupported P0 operator: {operator}')
    values = hidden.float()
    return (values + (alpha * values.norm(dim=-1, keepdim=True)) * vector.to(values)).to(hidden.dtype)


@contextmanager
def teacher_hooks(model, start, projections=None, condition=None):
    """Read or modify prediction states starting at the prompt's final token."""
    captured = {}
    handles = []
    if projections is not None:
        def capture(layer):
            def hook(module, inputs, output):
                hidden = output[0] if isinstance(output, tuple) else output
                states = hidden[0, start:].float()
                directions = projections[layer]
                values = {}
                if 'style' in directions:
                    values['style'] = ((states - directions['reference_centroid'].to(states))
                                       @ directions['style'].to(states)).cpu()
                if 'correctness' in directions:
                    values['correctness'] = float((states[len(states) // 2:] @ directions['correctness'].to(states)).mean())
                captured[layer] = values
            return hook

        for layer in projections:
            handles.append(model.model.layers[int(layer)].register_forward_hook(capture(layer)))
    if condition is not None:
        layer, operator, alpha, vector = condition

        def intervene(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            position = min(start, hidden.shape[1] - 1)  # cached decode supplies only the current state
            changed = torch.cat((hidden[:, :position], transform(hidden[:, position:], vector, operator, alpha)), dim=1)
            return (changed, *output[1:]) if isinstance(output, tuple) else changed

        handles.append(model.model.layers[int(layer)].register_forward_hook(intervene))
    try:
        yield captured
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def score_row(model, native, *, projections=None, condition=None, include_entropy=False):
    tokens = native['token_ids']
    if not tokens:
        return {'logps': torch.empty(0)}
    start = len(native['prompt_token_ids']) - 1
    with teacher_hooks(model, start, projections, condition) as values:
        hidden = response_hidden(model, native)
    scores = score_hidden(model, hidden, k=1, sampled=tokens, chunk=64, include_entropy=include_entropy)
    result = {'logps': scores['sampled_logps']}
    if include_entropy:
        result['entropy'] = scores['entropy']
    if projections is not None:
        result['projections'] = values
    return result


def score_models(output, role, reference=REFERENCE):
    from steer_opd.compass_scoring import load_text_scorer
    from steer_opd.stage_contracts import codec_key

    trajectory_path = committed_file(output / 'alignment', 'trajectories.pt')
    trajectories = torch.load(trajectory_path, weights_only=True, map_location='cpu')
    is_teacher = role == 'teacher'
    bank_path = committed_file(output / 'directions', 'directions.pt') if is_teacher else None
    bank = torch.load(bank_path, weights_only=True, map_location='cpu') if bank_path else None
    model_path, tokenizer = (TEACHER, TOKENIZER) if is_teacher else (reference, reference)
    model_id = checkpoint_content_id(ROOT / model_path)
    codec = load_codec(tokenizer)
    if is_teacher:
        fit = read_json(bank_path.parent / 'complete.json')
        if fit['teacher_content_id'] != model_id or fit['teacher_codec'] != codec_key(codec):
            raise ValueError('Teacher scoring must use the checkpoint and tokenizer that fitted the directions')
    config = [('reference', None, None, None)]
    if is_teacher:
        config = [('vanilla', None, None, None)]
        config.extend(spec for spec in conditions() if 'style' in bank[spec[1]])
    binding = stage_identity(stage='native_model_scores', input=file_sha256(trajectory_path),
        bank=file_sha256(bank_path) if bank_path else None, model=model_id, codec=codec_key(codec),
        code=file_sha256(Path(__file__)), score_batch_size=SCORE_BATCH_SIZE)
    model = None
    for name, layer, operator, alpha in config:
        stage = StageCheckpoint(output / 'scores' / name, digest({'input': binding, 'condition': name}))
        if stage.load():
            continue
        shards = []
        for start in range(0, len(trajectories), SCORE_BATCH_SIZE):
            rows = trajectories[start:start + SCORE_BATCH_SIZE]
            batch = StageCheckpoint(stage.output / f'{start:04d}', digest({'stage': stage.binding, 'start': start}))
            path = batch.output / 'scores.pt'
            if not batch.load():
                if model is None:
                    model = load_text_scorer(ROOT / model_path, codec)
                condition = (layer, operator, alpha, bank[layer]['style']) if layer is not None else None
                projections = bank if name == 'vanilla' else None
                result = [score_row(model, row['native'][role], projections=projections, condition=condition,
                                    include_entropy=is_teacher) for row in rows]
                atomic_torch(path, result)
                batch.commit([path], trajectories=len(rows))
                print(f'S0 {name}: {start + len(rows)}/{len(trajectories)}', flush=True)
            shards.append(path)
        stage.commit(shards, trajectories=len(trajectories), model_content_id=model_id)


def load_scores(output, name):
    folder = output / 'scores' / name
    stage = StageCheckpoint(folder, _receipt_binding(folder))
    receipt = stage.load()
    if not receipt:
        raise ValueError(f'Complete native scores are required for {name}')
    rows = [row for path in sorted(receipt['files'])
            for row in torch.load(folder / path, weights_only=True, map_location='cpu')]
    if len(rows) != receipt['trajectories']:
        raise ValueError(f'Native score count changed for {name}')
    return rows


def _receipt_binding(folder):
    return read_json(folder / 'complete.json')['binding']


def sampled_policy_loss(model, row, weights):
    """Use the full native student softmax and a fresh parameter-gradient forward."""
    from torch.utils.checkpoint import checkpoint

    ids = row['alignment']['source_token_ids']
    index = torch.nonzero(weights, as_tuple=True)[0]
    if not len(index):
        return None
    native = {'prompt_token_ids': row['student_prompt'], 'token_ids': ids}
    with torch.autocast('cuda', dtype=torch.bfloat16):
        hidden = response_hidden(model, native)
    device = hidden.device
    target = torch.as_tensor(ids, device=device)
    terms = []

    def head(states, token_ids, advantages):
        logits = model.lm_head(states).float()[:, :model._opd_vocab_size]
        if hasattr(model, '_opd_valid_output_ids'):
            valid = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
            valid[model._opd_valid_output_ids] = True
            logits = logits.masked_fill(~valid, -torch.inf)
        logp = logits.log_softmax(-1).gather(-1, token_ids[:, None]).squeeze(-1)
        return -(logp * advantages).sum()

    # Activation checkpointing here avoids retaining an answer-length vocabulary matrix for backward.
    for positions in index.split(64):
        positions_gpu = positions.to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            terms.append(checkpoint(head, hidden[positions_gpu], target[positions_gpu],
                                    weights[positions].to(device), use_reentrant=False))
    return torch.stack(terms).sum()


def gradient_comparison(model, trajectories, advantages):
    for parameter in model.parameters():
        parameter.grad = None
    vectors, token_counts = [], []
    for strict_part in (True, False):
        token_count = 0
        for row, advantage in zip(trajectories, advantages, strict=True):
            alignment = row['alignment']
            strict_mask = torch.tensor(row['strict'])
            mask = strict_mask if strict_part else torch.tensor(alignment['alignment_mask']) & ~strict_mask
            token_count += int(mask.sum())
            if mask.any():
                loss = sampled_policy_loss(model, row, advantage.masked_fill(~mask, 0.0))
                if loss is not None:
                    loss.backward()
        token_counts.append(token_count)
        gradients = []
        for parameter in model.parameters():
            gradients.append(parameter.grad.detach().cpu() if parameter.grad is not None else None)
            parameter.grad = None
        vectors.append(gradients)
    dot, strict_norm, multi_norm = 0., 0., 0.
    for x, y in zip(*vectors, strict=True):
        if x is not None:
            strict_norm += float(torch.linalg.vector_norm(x).square())
        if y is not None:
            multi_norm += float(torch.linalg.vector_norm(y).square())
        if x is not None and y is not None:
            dot += float(torch.dot(x.reshape(-1), y.reshape(-1)))
    denominator = (strict_norm * multi_norm) ** .5
    if token_counts[1] and (not denominator or not torch.isfinite(torch.tensor(denominator))):
        raise ValueError('Mixed-span P0 gradient audit did not produce finite nonzero directions')
    cosine = max(-1., min(1., dot / denominator)) if denominator else None
    return {'parameter_cosine': cosine, 'strict_tokens': token_counts[0], 'mismatch_tokens': token_counts[1],
            'strict_l2': strict_norm ** .5, 'mismatch_l2': multi_norm ** .5}


def audit_gradients(output):
    from steer_opd.compass_scoring import load_text_scorer
    from steer_opd.resumable_core import atomic_json

    trajectory_path = committed_file(output / 'alignment', 'trajectories.pt')
    trajectories = torch.load(trajectory_path, weights_only=True, map_location='cpu')
    teacher, reference = load_scores(output, 'vanilla'), load_scores(output, 'reference')
    checkpoint = checkpoint_content_id(ROOT / STUDENT)
    binding = stage_identity(stage='real_parameter_gradient_cosine', input=file_sha256(trajectory_path),
        frozen_scorers=[_receipt_binding(output / 'scores' / name) for name in ('vanilla', 'reference')],
        student=checkpoint, code=file_sha256(Path(__file__)))
    stage = StageCheckpoint(output / 'gradients', binding)
    if stage.load():
        return
    vanilla, compass = [], []
    for row, strong, weak in zip(trajectories, teacher, reference, strict=True):
        alignment = row['alignment']
        teacher_mean = native_logprob_means(alignment, 'teacher', strong['logps'])
        vanilla.append(teacher_mean - native_logprob_means(alignment, 'student', row['student_raw']))
        compass.append(teacher_mean - native_logprob_means(alignment, 'reference', weak['logps']))
    model, results = None, {}
    paths = []
    for name, advantages in (('vanilla', vanilla), ('compassopd', compass)):
        substage = StageCheckpoint(stage.output / name, digest({'gradient': binding, 'method': name}))
        path = substage.output / 'cosine.json'
        if not substage.load():
            if model is None:
                model = load_text_scorer(ROOT / STUDENT, load_codec(STUDENT)).float().requires_grad_(True)
            print(f'S0 full-parameter gradient audit for {name}', flush=True)
            result = gradient_comparison(model, trajectories, advantages)
            atomic_json(path, result)
            substage.commit([path], trajectories=len(trajectories))
        results[name] = read_json(path)
        paths.append(path)
    threshold = -.1
    conflict = any(item['parameter_cosine'] is not None and item['parameter_cosine'] < threshold
                   for item in results.values())
    path = stage.output / 'cosine.json'
    atomic_json(path, {'methods': results, 'threshold': threshold, 'student_content_id': checkpoint,
                       'alignment': 'strict_1to1' if conflict else 'spans'})
    stage.commit([path, *paths], trajectories=len(trajectories))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('teacher', 'reference', 'gradients'))
    parser.add_argument('--output', type=Path, default=Path(OUTPUT))
    parser.add_argument('--reference', default=REFERENCE)
    args = parser.parse_args()
    configure_seed(SEED)
    if args.stage == 'gradients':
        audit_gradients(ROOT / args.output)
    else:
        score_models(ROOT / args.output, args.stage, args.reference)


if __name__ == '__main__':
    main()
