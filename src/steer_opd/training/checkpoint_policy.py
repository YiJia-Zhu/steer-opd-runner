"""OPD checkpoint cadence and compatibility with earlier retention policies."""
from steer_opd.retention import ALL_MODELS_LATEST_STATE, CHECKPOINT_POLICIES as LEGACY_POLICIES
from steer_opd.retention import checkpoint_policy as legacy_checkpoint_policy, minimal


STEPWISE_LATEST_STATE = 'stepwise_latest_state_v1'
CHECKPOINT_POLICIES = (STEPWISE_LATEST_STATE, *LEGACY_POLICIES)


def checkpoint_policy(plan):
    if checkpoint_each_step(plan):
        return STEPWISE_LATEST_STATE
    return legacy_checkpoint_policy(plan)


def checkpoint_each_step(plan):
    return plan.get('checkpoint_retention') == STEPWISE_LATEST_STATE


def keep_model_history(plan):
    return checkpoint_policy(plan) in (ALL_MODELS_LATEST_STATE, STEPWISE_LATEST_STATE)


def manage_checkpoint_rotation(plan):
    return checkpoint_each_step(plan) or minimal(plan)
