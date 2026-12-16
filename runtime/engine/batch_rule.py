""
from collections import Counter

import torch


def adjust_value(raw, reward, success_rate, *, smooth=False):
    ""




    raw = raw.detach()
    if smooth:
        return torch.logaddexp(raw, reward.to(raw.dtype).log1p()) - (2 + success_rate).log()
    return torch.where(reward, torch.logaddexp(raw, torch.zeros_like(raw)), raw) - success_rate.log1p()


def adjust_value_b(raw, reward, wins, group_size):
    ""




    z = wins.log1p() - (group_size - wins).log1p() - raw.detach()
    return torch.where(reward, torch.sigmoid(-z), -torch.sigmoid(z))


def adjust_value_c(raw, reward, wins, group_size):
    ""
    if group_size < 2:
        raise ValueError('At least two responses are needed')
    margin = (group_size * reward.to(raw.dtype) - wins) / (group_size - 1)
    return margin + (1 - margin.abs()) * torch.tanh(0.5 * raw.detach())


def adjust_batch(batch, rows, *, group_size, rule=True):
    tensors = batch.batch
    raw = tensors['advantages'].detach()
    mask = tensors['response_mask'].bool()
    if raw.ndim != 2 or raw.shape != mask.shape or len(rows) != len(raw):
        raise ValueError('Rule-D needs one aligned advantage vector per rollout')
    groups = [r['question_id'] for r in rows]
    if group_size < 2 or any(n != group_size for n in Counter(groups).values()):
        raise ValueError('Rule-D requires complete question groups')
    passed = [r['cal_local_positive'] for r in rows]
    if any(type(y) is not bool for y in passed):
        raise ValueError('Expected binary outcomes from the training verifier')
    successes = Counter(q for q, y in zip(groups, passed, strict=True) if y)
    wins = raw.new_tensor([successes[q] for q in groups])[:, None]
    reward = torch.tensor(passed, dtype=torch.bool, device=raw.device)[:, None]
    if rule in ('odds', 'ties'):
        if not torch.isfinite(raw[mask]).all():
            raise ValueError('Non-finite RT input')
        credit = adjust_value_c if rule == 'ties' else adjust_value_b
        adv = credit(raw, reward, wins, group_size)
    elif rule is True or rule == 'smooth':
        adv = adjust_value(raw, reward, wins / group_size, smooth=rule == 'smooth')
    else:
        raise ValueError('Unknown Rule-D rule')
    adv = adv.masked_fill(~mask, 0.)
    if not torch.isfinite(adv).all():
        raise ValueError('Non-finite pooled advantages')
    tensors['advantages'] = adv
    for key in ('returns', 'token_level_scores', 'token_level_rewards'):
        tensors[key] = adv.clone()
    pos = mask & reward
    neg = mask & ~reward
    return dict(
        rule=rule, questions=len(set(groups)), successful_rollouts=sum(passed),
        mixed_questions=sum(n < group_size for n in successes.values()),
        valid_tokens=int(mask.sum()), positive_tokens=int(pos.sum()),
        metric_b1=float(raw[pos].clamp_max(0).abs().sum()),
        metric_b2=float(adv[pos].clamp_max(0).abs().sum()),
        metric_b3=float(raw[neg].clamp_max(0).abs().sum()),
        metric_b4=float(adv[neg].clamp_max(0).abs().sum()),
    )


EXTRA_RULES = ('aux_a', 'aux_b', 'aux_c', 'aux_d', 'aux_e',
                  'aux_f', 'aux_g', 'aux_h')


def aux_index(path):
    ""
    from rt_core.core_io import ROOT, read_json

    meta = read_json(ROOT / path)
    return {
        k: meta[k]
        for k in (
            'ref_records',
            'teacher_reference_sha256',
            'teacher_model_content_id',
            'output_dir',
        )
    }


def load_aux_data(plan, gold):
    ""
    from hashlib import sha256
    import json
    from rt_core.core_io import ROOT

    meta = plan['aux_records']
    if (
        meta['teacher_model_content_id'] != plan['assets']['model_content_ids']['teacher']
        or (ROOT / meta['output_dir']).resolve() != (ROOT / plan['input_data_dir']).resolve()
    ):
        raise ValueError('Teacher model or question pool differs from the pinned solution cache')

    s = plan['settings']
    n = int(s['train_batch_size']) * int(s['total_steps'])
    needed = set(list(gold)[:n])
    out = {}
    digest = sha256()
    with (ROOT / meta['ref_records']).open('rb') as stream:
        for line in stream:
            digest.update(line)
            raw = line.strip().rstrip(b',')
            if raw in (b'[', b']', b''):
                continue
            rec = json.loads(raw)
            q = rec['id']
            if q not in needed:
                continue
            if q in out or rec['model_content_id'] != meta['teacher_model_content_id']:
                raise ValueError('Duplicate solution or changed teacher')
            out[q] = {k: rec.get(k) for k in ('question', 'answer', 'text', 'finish_reason', 'stop_reason')}
    if digest.hexdigest() != meta['teacher_reference_sha256']:
        raise ValueError('The fallback cache has changed')
    return out


def batch_permute(refs, tokenizer):
    ""
    bins = {}
    for q, (source, text) in refs.items():
        length = len(tokenizer.encode(text, add_special_tokens=False))
        bins.setdefault(source, []).append((length, q))
    mapping = {}
    for group in bins.values():
        group.sort()
        if len(group) == 1:
            continue
        parts = {0: (0, [])}
        for i in range(2, len(group) + 1):
            parts[i] = min(
                (parts[i - n][0] + group[i - 1][0] - group[i - n][0],
                 parts[i - n][1] + [group[i - n:i]])
                for n in (2, 3) if i - n in parts
            )
        for block in parts[len(group)][1]:
            for (_, q), (_, other) in zip(block, block[1:] + block[:1], strict=True):
                mapping[q] = other
    return mapping


def build_aux_requests(rows, tokenizer, gold, fallback, group_size, *, rule=None):
    from rt_core.task_data import prompt_ids
    from rt_core.engine.eval_proto import graded_correct

    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r['question_id'], []).append(i)
    tasks, sources, skipped = [], Counter(), Counter()
    refs, eligible = {}, {}
    for q, indices in groups.items():
        question = rows[indices[0]]['question']
        if (
            q not in gold
            or len(indices) != group_size
            or any(
                rows[i]['question'] != question
                or (rows[i]['cal_local_positive'] and rows[i]['cal_local_negative'])
                for i in indices
            )
        ):
            raise ValueError('Inconsistent training group')
        wrong = [i for i in indices if rows[i]['cal_local_negative']]
        if not wrong:
            continue
        pos = next((i for i in indices if rows[i]['cal_local_positive']), None)
        if pos is not None:
            text = tokenizer.decode(
                rows[pos]['token_ids'], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            source = 'student'
        else:
            rec = fallback.get(q)
            if rec is None:
                skipped['missing'] += len(wrong)
                continue
            if rec['question'] != question or str(rec['answer']) != gold[q]:
                raise ValueError('Fallback solution bound to different question or label')
            text = rec['text']
            if (
                rec['finish_reason'] != 'stop'
                or rec['stop_reason'] == 'repetition_detected'
                or not text
                or not graded_correct(text, gold[q])
            ):
                skipped['invalid'] += len(wrong)
                continue
            source = 'teacher'
        refs[q] = (source, text)
        eligible[q] = (question, wrong)
    control = rule == 'aux_g'
    mapping = batch_permute(refs, tokenizer) if control else {q: q for q in refs}
    for q, (question, wrong) in eligible.items():
        if q not in mapping:
            skipped['singleton'] += len(wrong)
            continue
        source, text = refs[mapping[q]]
        prompt = list(
            prompt_ids(
                tokenizer,
                question + '\nReference solution:\n' + text.strip() + '\nEnd of reference solution.',
                enable_thinking=False,
            )
        )
        for i in wrong:
            tasks.append((i, prompt, rows[i]['token_ids']))
            sources[source] += 1
    lengths = [len(p) + len(y) for _, p, y in tasks]
    return tasks, dict(
        sources=dict(sources),
        skipped=dict(skipped),
        input_tokens=sum(lengths),
        max_length=max(lengths, default=0),
    )


@torch.no_grad()
def score_aux_requests(engine, tasks):
    ""
    result = {}
    if engine.get_data_parallel_size() != 1:
        raise ValueError('Solution scoring expects a single actor rank')
    with engine.eval_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        model = engine.module
        for i, p, y in tasks:
            if not p or not y or len(p) + len(y) > model.config.max_position_embeddings:
                raise ValueError('Solution scoring cannot truncate prompts or actions')
            ids = torch.tensor([p + y], device='cuda')
            positions = torch.arange(ids.shape[1], device=ids.device)[None, :]

            logits = model(
                input_ids=ids, position_ids=positions, use_cache=False, logits_to_keep=len(y) + 1
            ).logits
            scores = logits[0, -len(y) - 1 : -1]
            lp = torch.cat(
                [
                    -torch.nn.functional.cross_entropy(chunk.float(), labels, reduction='none')
                    for chunk, labels in zip(scores.split(512), ids[0, len(p) :].split(512), strict=True)
                ]
            )
            if len(lp) != len(y) or not torch.isfinite(lp).all():
                raise ValueError('Missing or non-finite solution scores')
            result[i] = lp.cpu()
            del scores, logits
    return result


def adjust_value_d(a, b, rule):
    ""
    if rule in ('aux_g', 'aux_h'):
        return a - b
    if rule == 'aux_f':
        return a - torch.minimum(a.abs(), (-b).clamp_min(0))
    if rule == 'aux_a':
        return torch.clamp(a, min=b.clamp_max(0), max=b.clamp_min(0))
    mean = (a + b) * 0.5
    if rule in ('aux_d', 'aux_e'):
        return torch.where(a * mean > 0, a + b, 0.0)
    if rule == 'aux_b':
        return torch.where(a * mean > 0, mean, 0.0)
    if rule == 'aux_c':
        return mean
    raise ValueError('Unknown solution rule')


@torch.no_grad()
def adjust_aux_batch(batch, rows, scored, conditional, rule):
    from rt_core.engine.batch_cal import route_batch
    from rt_core.engine.loss_fn import _span_means

    tensors = batch.batch
    old = tensors['old_log_probs']
    raw = tensors['advantages']
    residual = rule == 'aux_d'
    for i, (r, reply) in enumerate(zip(rows, scored, strict=True)):
        if i not in conditional:
            if r['cal_local_negative'] and not residual and rule != 'aux_g':
                tensors['response_mask'][i].zero_()
                raw[i].zero_()
            continue
        plan = reply['alignment']
        lp = conditional[i]
        if (
            not r['cal_local_negative']
            or lp.shape != (len(r['token_ids']),)
            or plan['source_token_ids'] != r['token_ids']
        ):
            raise ValueError('Mismatched conditional student scores')
        n = len(lp)

        def span(x):
            return _span_means(plan, x, 'student', torch.zeros_like(raw[i, :n]))

        b = span(lp) - span(old[i, :n])
        mask = tensors['response_mask'][i, :n].bool()
        adv = adjust_value_d(raw[i, :n], b, rule)
        if not torch.isfinite(adv[mask]).all():
            raise ValueError('Non-finite solution advantages')
        raw[i, :n] = adv.masked_fill(~mask, 0)
    if residual:
        for name in ('returns', 'token_level_scores', 'token_level_rewards'):
            tensors[name] = raw.clone()
        return dict(
            total_valid_tokens=int(tensors['response_mask'].sum()), rescored_trajectories=len(conditional)
        )
    return route_batch(batch, rows, branch_weight=2.0, denom_ref=40000)
