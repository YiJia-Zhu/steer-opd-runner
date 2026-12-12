""
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
from typing import Mapping

from rt_core.core_io import ROOT

ALIGNMENT = 'align_span_v1'
TERMINAL_EOS_POLICY = 'sampled_terminal_eos_same_marker_v1'
DEFAULT_REFERENCE = 'assets/models/Qwen3.5-0.8B'
MASKED_QUESTION = 'Solve the following math problem.'


@dataclass(frozen=True)
class TrainingLossConfig:
    loss_type: str = 'loss_a'
    anchor_coef: float = 0.5
    reference_model: str = DEFAULT_REFERENCE
    alignment: str = ALIGNMENT

    def __post_init__(self):
        if self.loss_type not in ('loss_a', 'loss_b', 'loss_c'):
            raise ValueError('loss_type must be loss_a, loss_b, or loss_c')
        if (isinstance(self.anchor_coef, bool) or not isinstance(self.anchor_coef, (int, float))
                or not math.isfinite(self.anchor_coef) or self.anchor_coef < 0):
            raise ValueError('anchor_coef must be finite and nonnegative')
        if not isinstance(self.reference_model, str) or not self.reference_model.strip():
            raise ValueError('Set a teacher-family reference checkpoint')
        if self.alignment != ALIGNMENT:
            raise ValueError('Both losses use the same RefAlign Appendix A.4 text alignment')

    @classmethod
    def from_experiment(cls, experiment: Mapping):
        ""
        return cls(**experiment.get('training_loss', {}))


def training_plan(experiment: Mapping, settings=None):
    ""





    settings = settings or TrainingLossConfig.from_experiment(experiment)
    roles = {
        'student': {'checkpoint': experiment['student'], 'trainable': True},
        'teacher': {'checkpoint': experiment['teacher'], 'trainable': False},
    }
    if settings.loss_type == 'loss_b':
        roles['reference'] = {'checkpoint': settings.reference_model, 'trainable': False,
                              'family_requirement': 'same_release_family_as_teacher',
                              'cal': False}
        roles['student_anchor'] = {'initial_checkpoint': experiment['student'], 'trainable': False,
                                   'snapshot_before_first_update': True, 'cal': False}
    sources = [*Path(__file__).resolve().parent.glob('*.py'), ROOT/'src/rt_core/span_align.py']
    return {
        'stage': 'rt_loss_preparation', 'training_started': False,
        'settings': asdict(settings), 'model_roles': roles,
        'loss_reduction': 'mean_over_valid_student_tokens',
        'terminal_eos_policy': TERMINAL_EOS_POLICY,
        'rollout_policy': 'current_student_on_policy',
        'student_logps': 'fresh_differentiable_forward_on_actual_rollout',
        'teacher_logps': 'observed_native_tokens_of_the_same_student_response',
        'reference_checkpoint_validation': 'required_before_training' if settings.loss_type == 'loss_b' else 'unused',
        'execution_hold': experiment.get('execution_hold'),
        'implementation_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(sources)},
    }
