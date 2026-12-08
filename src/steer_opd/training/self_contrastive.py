"""Question-masked self-contrastive teacher scoring (zero extra models)."""
import torch

from steer_opd.math_data import prompt_ids
from steer_opd.training.config import MASKED_QUESTION
from steer_opd.training.telemetry import event, phase


def score_masked_teacher(engine, codec, rows, usable, active, logs, request_id):
    """Score exact same teacher native response tokens under the question-masked prompt."""
    from steer_opd.easysteer_static import fixed_prefix_scores

    masked_prompt = prompt_ids(codec.tokenizer, MASKED_QUESTION, enable_thinking=False)
    masked_active = [{**r, 'prompt_token_ids': masked_prompt} for r in active]
    with phase(logs, 'teacher_masked_contrastive_scoring', trajectories=len(masked_active)):
        scores = (
            fixed_prefix_scores(engine, masked_active, [False] * len(masked_active), include_sampled=True)
            if masked_active else []
        )
        if scores:
            rescored = 0
            for idx_s, sc in enumerate(scores):
                if float(sc['sampled_logps'].float().mean()) < -5.0:
                    scores[idx_s] = fixed_prefix_scores(
                        engine, [masked_active[idx_s]], [False], include_sampled=True
                    )[0]
                    rescored += 1
            if rescored:
                event(logs, 'teacher_masked_gdn_glitch_rescored', request_id=request_id, count=rescored)
    values = [torch.empty(0) for _ in rows]
    for i, score in zip(usable, scores):
        values[i] = score['sampled_logps'].float().cpu()
    return values
