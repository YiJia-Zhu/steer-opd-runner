""
from collections import Counter

import torch


def adjust_value(raw, reward, success_rate, *, smooth=False):
    ""




    raw = raw.detach()
    if smooth:
        return torch.logaddexp(raw, reward.to(raw.dtype).log1p()) - (2 + success_rate).log()
    return torch.where(reward, torch.logaddexp(raw, torch.zeros_like(raw)), raw) - success_rate.log1p()


def adjust_batch(batch, rows, *, group_size, smooth=False):
    tensors = batch.batch
    raw = tensors['advantages']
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
    rate = raw.new_tensor([successes[q] / group_size for q in groups])[:, None]
    reward = torch.tensor(passed, dtype=torch.bool, device=raw.device)[:, None]
    adv = adjust_value(raw, reward, rate, smooth=smooth).masked_fill(~mask, 0.)
    if not torch.isfinite(adv).all():
        raise ValueError('Non-finite pooled advantages')
    tensors['advantages'] = adv
    for key in ('returns', 'token_level_scores', 'token_level_rewards'):
        tensors[key] = adv.clone()
    pos = mask & reward
    neg = mask & ~reward
    return dict(
        smooth=smooth, questions=len(set(groups)), successful_rollouts=sum(passed),
        mixed_questions=sum(n < group_size for n in successes.values()),
        valid_tokens=int(mask.sum()), positive_tokens=int(pos.sum()),
        metric_b1=float(raw[pos].clamp_max(0).abs().sum()),
        metric_b2=float(adv[pos].clamp_max(0).abs().sum()),
        metric_b3=float(raw[neg].clamp_max(0).abs().sum()),
        metric_b4=float(adv[neg].clamp_max(0).abs().sum()),
    )
