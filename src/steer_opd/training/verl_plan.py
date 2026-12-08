"""Frozen, CPU-previewable veRL recipe for on-policy distillation."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path

from steer_opd.resumable_core import ROOT, digest, read_json
from steer_opd.training.config import TERMINAL_EOS_POLICY, TrainingLossConfig
from steer_opd.training.rollout_seeds import SEED_POLICY
from steer_opd.training.rollout_logprobs import SOURCE as STUDENT_LOGPROB_SOURCE
from steer_opd.training.scoring_request import SCHEMA as SCORING_REQUEST_SCHEMA
from steer_opd.compass_alignment import INVALID_UTF8_POLICY, VERBATIM_RESPONSE_POLICY
from steer_opd.retention import MINIMAL,minimal
from steer_opd.training.checkpoint_policy import STEPWISE_LATEST_STATE, checkpoint_each_step, checkpoint_policy, keep_model_history
from steer_opd.training.paths import training_output_dir
from steer_opd.generation_policy import (DEFAULT_MAX_GENERATION_LENGTH, DEFAULT_STUDENT_PRESENCE_PENALTY,
    presence_penalty, student_sampling, training_sampling_policy, validate_training_sampling_policy)

VERL_REVISION = '61adb0c7eb90730306e7794c2bf248331211e657'
VERL_ARCHIVE_SHA256 = '8fdbb0f301a769b432db0c8fa847ebaa41f0471a91a748b4b2fcd1685ff755fb'
VERL_SOURCE = '.runtime/verl_training/verl-' + VERL_REVISION
PAIR = 'T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/'
DEFAULT_DATA = 'outputs/step_0_data/ablation/' + PAIR + 'n1024_all_train_seed42_v1'
PACKAGED_DATA = 'data/opd/n1024_all_train_seed42_v1'
SINGLE_GPU_PROFILE = 'single-gpu-shared'
SINGLE_GPU_MODE = 'shared_single_gpu'
A100_3090_GPU_PROFILE = 'a100-3090'
A100_2X3090_GPU_PROFILE = 'a100-2x3090'
A100_4X3090_GPU_PROFILE = 'a100-4x3090'
SHARED_A100_3X3090_GPU_PROFILE = 'a100-3x3090-shared'
SHARED_GPU_MODE = 'shared_two_gpu'
SHARED_FOUR_GPU_MODE = 'shared_four_gpu'
DEDICATED_GPU_MODE = 'dedicated_teacher_four_student'
DEDICATED_TWO_STUDENT_GPU_MODE = 'dedicated_teacher_two_student'
DEDICATED_GPU_PROFILES = {
    A100_2X3090_GPU_PROFILE: (2, DEDICATED_TWO_STUDENT_GPU_MODE),
    A100_4X3090_GPU_PROFILE: (4, DEDICATED_GPU_MODE),
}
DEDICATED_GPU_MODES = (DEDICATED_TWO_STUDENT_GPU_MODE, DEDICATED_GPU_MODE)
MIXED_GPU_PROFILES = (A100_3090_GPU_PROFILE, *DEDICATED_GPU_PROFILES, SHARED_A100_3X3090_GPU_PROFILE)
DEFAULT_BANK = ('outputs/step_2_sv/ablation/' + PAIR +
    'n1024_slerp0.1_S26_T29_seed42_trainall_Tgen16384_Sgen16384_Ttemp1_Tp1_pp2_v1_st_global_all_full_v3/reader_teacher/banks/S-T_global.pt')


def gpu_ids(value):
    ids = tuple(int(v) for v in value.split(',')) if isinstance(value, str) else tuple(value)
    if not ids or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('GPU groups must contain unique physical nonnegative IDs')
    return ids


@dataclass(frozen=True)
class VerlSettings:
    gpu_pool: tuple = (0, 1)
    train_batch_size: int = 32
    total_steps: int = 64
    learning_rate: float = 1e-6
    micro_batch_size: int = 1
    max_response_length: int = DEFAULT_MAX_GENERATION_LENGTH
    score_max_model_len: int = 24576
    teacher_layer: int = 29
    alpha: float = 0.1
    operator: str = 'slerp'
    sv_bank: str = DEFAULT_BANK
    teacher_memory: float = 0.75
    reference_memory: float = 0.06
    anchor_memory: float = 0.18
    rollout_memory: float = 0.8
    save_freq: int = 16
    checkpoint_retention: str = STEPWISE_LATEST_STATE
    gpu_wait_seconds: int = 3600
    scorer_timeout: int = 1800
    run_name: str = 'verl_st_global_shared2_pp2_len16384_minimal_v1'
    rollout_n: int = 4
    presence_penalty: float = DEFAULT_STUDENT_PRESENCE_PENALTY
    monitor_overlap: bool = False
    monitor_evaluation: bool = False
    evaluation_freq: int = 16
    evaluation_max_response_length: int | None = DEFAULT_MAX_GENERATION_LENGTH
    gpu_profile: str | None = None
    teacher_gpu: int | None = None
    student_vllm_runner: str | None = None
    student_vllm_sync_scheduling: bool = False
    student_rollout_exclude_gpus: tuple = ()
    actor_activation_offload: bool = True
    keep_teacher_resident: bool = False
    split_a100_rollout: bool = False

    def __post_init__(self):
        from steer_opd.operators import validate_operator
        from steer_opd.stage_io import safe_name
        pool=gpu_ids(self.gpu_pool)
        if self.gpu_profile not in (None, SINGLE_GPU_PROFILE, *MIXED_GPU_PROFILES):
            raise ValueError(f'Unknown GPU profile: {self.gpu_profile}')
        if self.gpu_profile in DEDICATED_GPU_PROFILES:
            student_count, _ = DEDICATED_GPU_PROFILES[self.gpu_profile]
            if self.teacher_gpu is None or len(pool) != student_count:
                raise ValueError(f'Use one dedicated teacher GPU and {student_count} student GPUs')
            gpu_ids((self.teacher_gpu, *pool))
        elif self.gpu_profile == SHARED_A100_3X3090_GPU_PROFILE:
            if len(pool) != 4 or self.teacher_gpu is not None:
                raise ValueError('Use four shared physical GPUs with an A100 first')
        elif self.gpu_profile == SINGLE_GPU_PROFILE:
            if len(pool) != 1 or self.teacher_gpu is not None:
                raise ValueError('Use one physical GPU shared by the teacher and student')
        elif len(pool) != 2 or self.teacher_gpu is not None:
            raise ValueError('Use exactly two shared physical GPUs')
        if self.keep_teacher_resident and self.teacher_gpu is None:
            raise ValueError('Teacher residency requires a dedicated teacher GPU')
        if self.split_a100_rollout and (
            self.gpu_profile != A100_4X3090_GPU_PROFILE or self.keep_teacher_resident
            or self.student_rollout_exclude_gpus
        ):
            raise ValueError('Split rollout requires four RTX 3090s and an A100 that the teacher can release')
        if self.student_vllm_runner not in (None, 'v1', 'v2'):
            raise ValueError('Unknown student vLLM model runner')
        if self.student_rollout_exclude_gpus:
            excluded=gpu_ids(self.student_rollout_exclude_gpus)
            if not set(excluded) < set(pool):
                raise ValueError('Rollout exclusions must leave at least one admitted student GPU serving requests')
        if self.train_batch_size > 1024:raise ValueError('Training batch exceeds the unified 1024-question pool')
        if self.train_batch_size < len(pool) or self.train_batch_size % len(pool):
            raise ValueError('Global training batch must divide evenly across student FSDP ranks')
        if min(self.total_steps, self.micro_batch_size, self.max_response_length, self.save_freq) < 1:
            raise ValueError('Positive steps, lengths, microbatch and checkpoint frequency required')
        evaluation_length = self.evaluation_max_response_length
        if evaluation_length is not None and (type(evaluation_length) is not int or evaluation_length < 1):
            raise ValueError('Evaluation response length must be a positive integer')
        if not 0 <= self.teacher_layer < 40:raise ValueError('Invalid teacher block')
        validate_operator(self.operator, self.alpha)
        if not 0 < self.learning_rate < 1:raise ValueError('Invalid learning rate')
        if self.score_max_model_len <= 1024 + self.max_response_length:
            raise ValueError('Leave room for teacher retokenization and one completion token')
        if any(not 0 < v < 1 for v in (self.teacher_memory, self.reference_memory, self.anchor_memory, self.rollout_memory)):
            raise ValueError('Memory fractions must be in (0,1)')
        if self.rollout_n<1:raise ValueError('Positive responses per prompt required')
        if self.evaluation_freq<1:raise ValueError('Positive evaluation frequency required')
        if self.gpu_wait_seconds<0:raise ValueError('GPU wait seconds must be nonnegative')
        checkpoint_policy({'checkpoint_retention':self.checkpoint_retention})
        safe_name(self.run_name)
        presence_penalty({'presence_penalty': self.presence_penalty})


def build_verl_plan(experiment, settings=None, loss=None):
    settings, loss = settings or VerlSettings(), loss or TrainingLossConfig.from_experiment(experiment)
    dedicated = settings.teacher_gpu is not None
    shared_four = settings.gpu_profile == SHARED_A100_3X3090_GPU_PROFILE
    if (dedicated or shared_four) and loss.loss_type != 'traditional_opd':
        raise ValueError('This A100 profile requires a single frozen teacher scorer')
    base = training_output_dir(experiment,settings.run_name,PAIR)
    source = Path(experiment.get('training_input_data_dir',experiment['input_data_dir']))
    single_gpu = settings.gpu_profile == SINGLE_GPU_PROFILE
    if single_gpu and source == Path(DEFAULT_DATA):
        source = Path(PACKAGED_DATA)
    questions = ROOT / source / 'questions_source.json'
    original = read_json(questions)
    ids=[q['id'] for q in original]
    if len(original)!=1024 or len(set(ids))!=1024:
        raise ValueError('Use the complete frozen 1024-question training pool with unique IDs')
    if len(original)%settings.train_batch_size:
        raise ValueError('Training batch must divide the full question pool; never drop tail questions')
    inputs=[questions]
    membership=ROOT/source/'train_ids.json'
    if membership.exists():
        record=read_json(membership)
        if record['train_ids']!=ids or record['source_sha256']!=hashlib.sha256(questions.read_bytes()).hexdigest():
            raise ValueError('Unified training question membership changed')
        inputs.append(membership)
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in inputs}
    deployment = asdict(settings)
    evaluation_length = deployment.pop('evaluation_max_response_length')
    if settings.monitor_evaluation:
        deployment['evaluation_max_response_length'] = evaluation_length or settings.max_response_length
    if not dedicated:
        deployment.pop('teacher_gpu')
    if settings.student_vllm_runner is None:
        deployment.pop('student_vllm_runner')
    if not settings.student_vllm_sync_scheduling:
        deployment.pop('student_vllm_sync_scheduling')
    if not settings.student_rollout_exclude_gpus:
        deployment.pop('student_rollout_exclude_gpus')
    if settings.actor_activation_offload:
        deployment.pop('actor_activation_offload')
    if not settings.keep_teacher_resident:
        deployment.pop('keep_teacher_resident')
    if not settings.split_a100_rollout:
        deployment.pop('split_a100_rollout')
    if settings.gpu_profile is None:
        deployment.pop('gpu_profile')
    else:
        # Leave room for the sleeping student replica and its CUDA context on the A100.
        deployment['teacher_memory'] = 0.90 if single_gpu and loss.loss_type == 'compass_opd' else (0.92 if shared_four or settings.split_a100_rollout else 0.96)
    if dedicated:
        schema = 'steer_verl_training_dedicated_teacher_v1'
        _, resource_mode = DEDICATED_GPU_PROFILES[settings.gpu_profile]
    elif shared_four:
        schema, resource_mode = 'steer_verl_training_shared_four_gpu_v1', SHARED_FOUR_GPU_MODE
    elif single_gpu:
        schema, resource_mode = 'steer_verl_training_shared_single_gpu_v1', SINGLE_GPU_MODE
    else:
        schema, resource_mode = 'steer_verl_training_shared_two_gpu_v8', SHARED_GPU_MODE
    plan = {'schema': schema, 'verl_revision': VERL_REVISION,
            'verl_source': VERL_SOURCE, 'output': str(base), 'settings': deployment,
            'training_loss': asdict(loss), 'student': experiment['student'], 'teacher': experiment['teacher'],
            'tokenizer_paths': experiment['tokenizer_paths'], 'seed': 42, 'input_sha256': hashes,
            'input_data_dir': str(source), 'data_policy':'all_train','train_split':'all','train_questions':1024,
            'training_ids_sha256':digest(ids),'question_source_sha256':hashes[str(questions.relative_to(ROOT))],
            'automatic_evaluation': settings.monitor_evaluation, 'steering_role': 'teacher', 'direction': 'S-T',
            'granularity': 'global', 'gate': 'all', 'strength_policy': 'fixed',
            'student_rollout_steering': False, 'student_training_steering': False,
            'request_seed_policy': SEED_POLICY,
            'student_logprob_source': STUDENT_LOGPROB_SOURCE,
            'sampling_policy': training_sampling_policy(deployment),
            'scoring_request_schema': SCORING_REQUEST_SCHEMA,
            'terminal_eos_policy': TERMINAL_EOS_POLICY,
            'invalid_utf8_alignment_policy': INVALID_UTF8_POLICY,
            'response_encoding_policy': VERBATIM_RESPONSE_POLICY,
            'retention_policy':experiment.get('retention_policy',MINIMAL),
            'checkpoint_retention':settings.checkpoint_retention,
            'resource_mode':resource_mode,
            'gpu_admission':'single_admission_for_whole_pool',
            'phase_order':['student_rollout','student_rollout_logprob_reuse','frozen_scoring','student_update'],
            'on_policy': {'ppo_epochs': 1, 'optimizer_steps_per_rollout_batch': 1,
                          'rollout_n': settings.rollout_n, **student_sampling(deployment),
                          'sampling_matches_raw_model': False},
            'execution_hold': experiment.get('execution_hold'), 'training_started': False,
            'gpu_training_acceptance': 'pending'}
    if single_gpu:
        plan['gpu_residency'] = 'sleep_teacher_and_offload_student_between_steps'
    if settings.split_a100_rollout:
        plan['student_rollout'] = {
            'routing': 'equal_question_split',
            'scheduler_limits': 'vllm_defaults',
            'groups': [
                {'gpu_ids': list(settings.gpu_pool), 'dp': 4, 'tp': 1, 'routing': 'vllm_native'},
                {'gpu_ids': [settings.teacher_gpu], 'dp': 1, 'tp': 1, 'shares_gpu_with': 'teacher'},
            ],
        }
    # VERL materializes a validation dataset even for a bounded acceptance run.
    # Gold benchmarks stay outside the training pool; only the monitor enables GPU evaluation.
    from steer_opd.training.benchmarks import benchmark_rows
    _,plan['evaluation']=benchmark_rows(original)
    plan['input_sha256'].update(plan['evaluation']['sources'])
    sources = [*Path(__file__).resolve().parent.glob('*.py'),
               *Path(__file__).resolve().parent.glob('*.yaml'), ROOT/'src/steer_opd/compass_alignment.py',
               ROOT/'src/steer_opd/easysteer_static.py', ROOT/'src/steer_opd/easysteer_worker.py',
               ROOT/'scripts/run_on_idle_gpus.py', ROOT/'src/steer_opd/generation_policy.py',
               ROOT/'src/steer_opd/retention.py']
    from steer_opd.training.rethinking_defaults import provenance
    plan['rethinking_defaults']=provenance()
    if settings.gpu_profile in MIXED_GPU_PROFILES:
        adaptations = plan['rethinking_defaults']['adaptations']
        adaptations['gpu_count'] = (
            'Dedicated A100 for teacher EasySteer TP1; student FSDP2 with CPU offload '
            f'and rollout TP1 on {len(settings.gpu_pool)} RTX 3090s.'
        ) if dedicated else (
            f'Shared A100 and {len(settings.gpu_pool)-1} RTX 3090 GPU(s); teacher EasySteer TP1 on the A100; '
            'student FSDP2 with CPU offload and rollout TP1 on the entire shared pool.'
        )
        adaptations['offload'] = (
            'FSDP2 CPU offload for student parameters, gradients and optimizer states; '
            'synchronize each accumulated microbatch and retain the scorer sleep/wake protocol.'
        )
    elif single_gpu:
        plan['rethinking_defaults']['adaptations'].update(
            gpu_count='One shared GPU; teacher and student rollout use TP1 and student training uses one FSDP2 rank.',
            offload='Use FSDP2 without CPUOffloadPolicy during the update. Keep blocking sleep and explicit CPU offload at phase handovers.',
        )
    if checkpoint_each_step(plan):
        plan['rethinking_defaults']['adaptations']['checkpoint_retention'] = (
            'Save model, optimizer, scheduler, RNG, and dataloader state every step. '
            f'Keep model weights every {settings.save_freq} steps and at the final step. '
            'Retire the previous resume state after committing the newer checkpoint.'
        )
    if settings.split_a100_rollout:
        plan['rethinking_defaults']['adaptations']['gpu_count'] = (
            'Student FSDP2 on four RTX 3090s. Student rollout uses one vLLM DP4 server on those cards '
            'and one TP1 server on the A100. Frozen teacher TP1 uses the A100 during scoring.'
        )
    if experiment.get('p0_training'):
        from steer_opd.training.p0_protocol import evaluation_rows, gold_answers

        protocol = experiment['p0_training']
        if (set(protocol) - {'gold', 'alignment', 'defer_evaluation'} or 'gold' not in protocol
                or protocol.get('alignment') not in ('spans', 'strict_1to1')
                or type(protocol.get('defer_evaluation', False)) is not bool
                or not settings.monitor_evaluation or not 16 <= settings.total_steps <= 32):
            raise ValueError('P0 training requires the common loss mask, gold answers, 16–32 steps and evaluation')
        gold_answers(questions, ROOT / protocol['gold'])
        gold_sha = hashlib.sha256((ROOT / protocol['gold']).read_bytes()).hexdigest()
        plan['p0_training'] = {**protocol, 'mask_repeated_without_eos': True, 'gold_sha256': gold_sha}
        if protocol.get('defer_evaluation'):
            plan['automatic_evaluation'] = False
            plan.pop('evaluation_response_format', None)
        plan['input_sha256'][protocol['gold']] = gold_sha
        validation, metadata = benchmark_rows(original)
        _, plan['evaluation'] = evaluation_rows(validation, metadata)
    plan['implementation_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in sorted(sources)}
    plan=json.loads(json.dumps(plan))
    plan['binding'] = digest(plan)
    return plan


def verl_overrides(plan):
    """Use the pinned public config; teacher Top-K distillation stays disabled."""
    sampling = validate_training_sampling_policy(plan)
    s, root = plan['settings'], ROOT/plan['output']
    if plan.get('student_logprob_source') != STUDENT_LOGPROB_SOURCE:
        raise ValueError('Prepare a new training plan with the vLLM rollout logprob source')
    if plan.get('scoring_request_schema') != SCORING_REQUEST_SCHEMA:
        raise ValueError('Prepare a new training plan with array-backed scoring requests')
    from steer_opd.training.rethinking_defaults import inherited_overrides
    training_length = s['max_response_length']
    response_width = max(training_length, s.get('evaluation_max_response_length', training_length))
    overrides={
        **inherited_overrides(),
        'trainer.use_v1': False, 'model_engine': 'dp',
        'data.train_files': [str(root/'data/train.parquet')],
        'data.val_files': [str(root/'data/benchmarks.parquet')],
        'data.train_batch_size': s['train_batch_size'], 'data.shuffle': False,
        'data.max_prompt_length': 1024, 'data.max_response_length': s['max_response_length'],
        'data.filter_overlong_prompts': True, 'data.truncation': 'error',
        'data.apply_chat_template_kwargs': {'enable_thinking': False},
        'actor_rollout_ref.model.path': str(ROOT/plan['student']),
        'actor_rollout_ref.model.use_remove_padding': True,
        'actor_rollout_ref.model.enable_gradient_checkpointing': True,
        'actor_rollout_ref.actor.strategy': 'fsdp',
        'actor_rollout_ref.actor.ppo_mini_batch_size': s['train_batch_size'],
        'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu': s['micro_batch_size'],
        'actor_rollout_ref.actor.ppo_epochs': 1, 'actor_rollout_ref.actor.shuffle': False,
        'actor_rollout_ref.actor.use_dynamic_bsz': True,
        'actor_rollout_ref.actor.ppo_max_token_len_per_gpu':32768,
        'actor_rollout_ref.actor.optim.lr': s['learning_rate'],
        'actor_rollout_ref.actor.fsdp_config.param_offload': True,
        'actor_rollout_ref.actor.fsdp_config.batch_invariant': True,
        'actor_rollout_ref.model.use_fused_kernels': False,
        'actor_rollout_ref.actor.fsdp_config.optimizer_offload': True,
        'actor_rollout_ref.actor.entropy_coeff': 0., 'actor_rollout_ref.actor.use_kl_loss': False,
        'actor_rollout_ref.actor.calculate_entropy': False,
        'actor_rollout_ref.rollout.free_cache_engine':True,
        'actor_rollout_ref.rollout.name': 'vllm', 'actor_rollout_ref.rollout.n': s['rollout_n'],
        'actor_rollout_ref.rollout.max_model_len': 1024 + response_width,
        'actor_rollout_ref.rollout.tensor_model_parallel_size': 1,
        'actor_rollout_ref.rollout.gpu_memory_utilization': s['rollout_memory'],
        # veRL copies this temperature to the actor forward. The agent applies
        # the frozen student sampling policy separately to every vLLM request.
        'actor_rollout_ref.rollout.temperature': 1.,
        'actor_rollout_ref.rollout.top_p': sampling['top_p'],
        'actor_rollout_ref.rollout.top_k': sampling['top_k'], 'actor_rollout_ref.rollout.seed': 42,
        'actor_rollout_ref.rollout.calculate_log_probs': True,
        'actor_rollout_ref.rollout.engine_kwargs.vllm.logprobs_mode':'raw_logprobs',
        'actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs':16,
        'actor_rollout_ref.rollout.agent.default_agent_loop': 'steer_opd_single_turn',
        'actor_rollout_ref.rollout.agent.agent_loop_config_path': str(Path(__file__).resolve().parent/'verl_agent.yaml'),
        'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu': s['micro_batch_size'],
        'actor_rollout_ref.rollout.log_prob_use_dynamic_bsz': True,
        'actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu':32768,
        'algorithm.adv_estimator': 'token_reward_direct',
        'algorithm.use_kl_in_reward': False,
        # Only use the upstream old-policy bypass. The project's registered
        # sampled OPD loss remains in charge; no PPO/IS/RS/centering is enabled.
        'algorithm.rollout_correction': {'bypass_mode':True,'rollout_is':None,
            'rollout_rs':None,'loss_type':'reinforce','score_centering':False},
        'critic.enable': False, 'reward.reward_model.enable': False, 'distillation.enabled': False,
        'reward.custom_reward_function.path': str(Path(__file__).resolve().parent/'verl_reward.py'),
        'reward.custom_reward_function.name': 'compute_score',
        'trainer.n_gpus_per_node': len(s['gpu_pool']), 'trainer.nnodes': 1,
        'trainer.total_epochs': math.ceil(s['total_steps']/max(1,plan['train_questions']//s['train_batch_size'])), 'trainer.total_training_steps': s['total_steps'],
        'trainer.val_before_train': False, 'trainer.test_freq': -1,
        'trainer.save_freq': 1 if checkpoint_each_step(plan) else s['save_freq'],
        'trainer.max_actor_ckpt_to_keep': None if keep_model_history(plan) else 1,
        'trainer.logger': ['console','tensorboard'],
        'trainer.project_name': 'steer_opd', 'trainer.experiment_name': s['run_name'],
        'trainer.default_local_dir': str(root/'checkpoints'), 'trainer.resume_mode': 'auto',
        'ray_kwargs.ray_init.num_gpus': len(s['gpu_pool']),
        'ray_kwargs.ray_init.address':'local',
        'ray_kwargs.ray_init.namespace':s['run_name'],
        'ray_kwargs.ray_init.num_cpus':32,
        'ray_kwargs.ray_init.include_dashboard':False,
        'ray_kwargs.ray_init.object_store_memory':2*1024**3,
        # The launcher uses a short project-local path for Unix sockets.
        'ray_kwargs.ray_init._temp_dir':os.environ.get('RAY_TMPDIR', str(ROOT/'r')),
        'ray_kwargs.ray_init.runtime_env.env_vars.TENSORBOARD_DIR':str(root/'logs/tensorboard/train'),
    }
    if checkpoint_each_step(plan):
        overrides.update({
            'actor_rollout_ref.actor.checkpoint.async_save': False,
            'actor_rollout_ref.actor.checkpoint.save_contents': ['model', 'optimizer', 'extra'],
            'actor_rollout_ref.actor.checkpoint.load_contents': ['model', 'optimizer', 'extra'],
        })
    if s.get('gpu_profile') in (*MIXED_GPU_PROFILES, SINGLE_GPU_PROFILE):
        overrides.update({
            'actor_rollout_ref.actor.strategy': 'fsdp2',
            'actor_rollout_ref.actor.fsdp_config.strategy': 'fsdp2',
            'actor_rollout_ref.actor.fsdp_config.offload_policy': s.get('gpu_profile') != SINGLE_GPU_PROFILE,
            'actor_rollout_ref.actor.fsdp_config.use_no_sync_for_gradient_accumulation': False,
            'actor_rollout_ref.actor.ppo_max_token_len_per_gpu': 1024 + s['max_response_length'],
        })
    if s.get('gpu_profile') == SINGLE_GPU_PROFILE:
        overrides.update({
            'actor_rollout_ref.rollout.data_parallel_size': 1,
            'actor_rollout_ref.rollout.enforce_eager': True,
        })
    if s.get('student_vllm_runner') is not None:
        overrides['ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_V2_MODEL_RUNNER'] = (
            '1' if s['student_vllm_runner'] == 'v2' else '0'
        )
    if s.get('split_a100_rollout'):
        overrides.pop('actor_rollout_ref.rollout.max_num_batched_tokens', None)
        overrides.update({
            'actor_rollout_ref.rollout.data_parallel_size': 4,
            'actor_rollout_ref.rollout.checkpoint_engine.backend': 'steer_opd_a100',
            'actor_rollout_ref.rollout.checkpoint_engine.custom_backend_module':
                'steer_opd.training.rollout_weight_transfer',
            'actor_rollout_ref.rollout.checkpoint_manager_class':
                'steer_opd.training.split_rollout.SplitCheckpointManager',
        })
    if s.get('student_vllm_sync_scheduling'):
        overrides['actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling'] = False
    if s.get('actor_activation_offload') is False:
        overrides['actor_rollout_ref.model.enable_activation_offload'] = False
    if s['monitor_evaluation'] and plan.get('automatic_evaluation', True):
        if response_width > training_length:
            # The per-request cap controls generation. The shared worker must also fit the longer output.
            overrides['actor_rollout_ref.rollout.response_length'] = response_width
        overrides.update({
            'data.val_files':[str(root/'data/benchmarks.parquet')],
            'data.validation_shuffle':False,
            'trainer.val_before_train':True,'trainer.test_freq':s['evaluation_freq'],
            'actor_rollout_ref.rollout.val_kwargs.n':1,
            'actor_rollout_ref.rollout.val_kwargs.do_sample':True,
            'actor_rollout_ref.rollout.val_kwargs.temperature':sampling['temperature'],
            'actor_rollout_ref.rollout.val_kwargs.top_p':sampling['top_p'],
            'actor_rollout_ref.rollout.val_kwargs.top_k':sampling['top_k'],
            'trainer.validation_data_dir':str(root/'evaluation/generations'),
            'trainer.rollout_data_dir':str(root/'rollouts'),
        })
    if s.get('monitor_overlap'):
        overrides.update({
            'actor_rollout_ref.rollout.agent.default_agent_loop':'steer_opd_top16_single_turn',
            'actor_rollout_ref.rollout.agent.agent_loop_config_path':str(Path(__file__).resolve().parent/'overlap_agent.yaml'),
            'actor_rollout_ref.rollout.engine_kwargs.vllm.logprobs_mode':'raw_logprobs',
            'actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs':16,
        })
    if minimal(plan):
        overrides.update({'trainer.max_actor_ckpt_to_keep':None,
            'trainer.rollout_data_dir':None,'trainer.validation_data_dir':None,
            'trainer.log_val_generations':0})
    if plan.get('resume_source') and not (root/'checkpoints/latest_checkpointed_iteration.txt').exists():
        overrides.update({'trainer.resume_mode':'resume_path',
                          'trainer.resume_from_path':str(ROOT/plan['resume_source']['checkpoint'])})
    return overrides
