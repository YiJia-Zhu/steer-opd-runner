"""Shared defaults for future generation, distinct from raw probability scores."""
import math
from numbers import Real

DEFAULT_PRESENCE_PENALTY = 2.0
DEFAULT_STUDENT_PRESENCE_PENALTY = 0.0
DEFAULT_MAX_GENERATION_LENGTH = 16384
REPETITION_DETECTION = {'min_pattern_size': 1, 'max_pattern_size': 64, 'min_count': 8}
PRESENCE_FIELD = 'steer_opd_presence_penalty'
POLICY_VERSION = 'controlled_student_sampling_raw_model_scores_v2'
RAW_PROBABILITY_BASIS = 'raw_model_logprobs_before_sampling_transforms'


def presence_penalty(config=None, *, require_explicit=False):
    config = {} if config is None else config
    if require_explicit and 'presence_penalty' not in config:
        raise ValueError('Prepare a new generation job with explicit presence_penalty')
    value = config.get('presence_penalty', DEFAULT_PRESENCE_PENALTY)
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not -2 <= value <= 2:
        raise ValueError('presence_penalty must be a finite number in [-2, 2]')
    return float(value)


def student_sampling(config=None):
    config = {} if config is None else config
    penalty = config.get('presence_penalty', DEFAULT_STUDENT_PRESENCE_PENALTY)
    return {'temperature': 0.7, 'top_p': 0.8, 'top_k': 20,
            'presence_penalty': presence_penalty({'presence_penalty': penalty})}


def static_generation_sampling(config, role):
    if role == 'student':
        sampling = student_sampling()
    else:
        sampling = {'temperature': config['reference_temperature'], 'top_p': config['reference_top_p'],
                    'top_k': -1, 'presence_penalty': presence_penalty(config)}
    return {**sampling, 'repetition_detection': dict(REPETITION_DETECTION)}


def vllm_repetition_detection():
    from vllm.sampling_params import RepetitionDetectionParams

    return RepetitionDetectionParams(**REPETITION_DETECTION)


def training_sampling_policy(config):
    return {'version': POLICY_VERSION, **student_sampling(config),
            'repetition_detection': dict(REPETITION_DETECTION),
            'probability_basis': RAW_PROBABILITY_BASIS,
            'raw_logprobs_are_behavior_logprobs': False,
            'loss': 'sampled_raw_model_opd_on_controlled_rollouts',
            'importance_correction': 'none',
            'note': 'Sampling uses temperature and truncation. OPD and Top16 use raw model probabilities.'}


def validate_training_sampling_policy(plan):
    settings = plan.get('settings', {})
    if ('presence_penalty' not in settings or
            plan.get('sampling_policy') != training_sampling_policy(settings)):
        raise ValueError('Prepare a new training plan with explicit presence_penalty and raw-model probability semantics')
    return plan['sampling_policy']
