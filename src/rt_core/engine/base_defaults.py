""
from rt_core.vec_store import file_sha256
from rt_core.core_io import ROOT,read_json

REVISION='ac26e38d6f1572eb027597b48a9f4e01f6915ef8'
REFERENCE='ref/runtime_defaults.json'
REFERENCE_SHA256='3990dedd8e7f3ff2801675271731e50113d31bb97b9c3268664ed329c945d529'


def defaults():
    path=ROOT/REFERENCE
    if file_sha256(path)!=REFERENCE_SHA256:raise ValueError('Pinned BaseRuntime configuration evidence changed')
    packet=read_json(path)
    if packet['reference_commit']!=REVISION:raise ValueError('BaseRuntime source revision changed')
    return {v['key']:v['reference'] for v in packet['paper_default_checks']}


def inherited_overrides():
    values=defaults()
    keys=[
        'data.shuffle','data.max_prompt_length','data.max_response_length','data.filter_overlong_prompts',
        'data.truncation','data.return_raw_chat','actor_rollout_ref.model.use_remove_padding',
        'actor_rollout_ref.model.enable_activation_offload','actor_rollout_ref.model.enable_gradient_checkpointing',
        'actor_rollout_ref.actor.strategy','actor_rollout_ref.actor.optim.lr',
        'actor_rollout_ref.actor.optim.optimizer','actor_rollout_ref.actor.optim.betas',
        'actor_rollout_ref.actor.optim.weight_decay','actor_rollout_ref.actor.optim.lr_scheduler_type',
        'actor_rollout_ref.actor.optim.lr_warmup_steps_ratio','actor_rollout_ref.actor.ppo_epochs',
        'actor_rollout_ref.actor.use_dynamic_bsz','actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu',
        'actor_rollout_ref.actor.ppo_max_token_len_per_gpu','actor_rollout_ref.actor.ulysses_sequence_parallel_size',
        'actor_rollout_ref.actor.use_kl_loss','actor_rollout_ref.actor.loss_agg_mode',
        'actor_rollout_ref.actor.entropy_coeff','actor_rollout_ref.actor.grad_clip',
        'actor_rollout_ref.actor.clip_ratio','actor_rollout_ref.actor.clip_ratio_low',
        'actor_rollout_ref.actor.clip_ratio_high','actor_rollout_ref.actor.clip_ratio_c',
        'actor_rollout_ref.actor.fsdp_config.forward_prefetch','actor_rollout_ref.actor.fsdp_config.model_dtype',
        'actor_rollout_ref.rollout.name','actor_rollout_ref.rollout.temperature',
        'actor_rollout_ref.rollout.top_p','actor_rollout_ref.rollout.top_k',
        'actor_rollout_ref.rollout.log_prob_use_dynamic_bsz','actor_rollout_ref.rollout.tensor_model_parallel_size',
        'actor_rollout_ref.rollout.max_model_len','actor_rollout_ref.rollout.max_num_batched_tokens',
        'actor_rollout_ref.rollout.repetition_penalty','actor_rollout_ref.rollout.calculate_log_probs',
        'actor_rollout_ref.rollout.val_kwargs.do_sample','actor_rollout_ref.rollout.val_kwargs.n',
        'actor_rollout_ref.rollout.val_kwargs.temperature','actor_rollout_ref.rollout.val_kwargs.top_p',
        'trainer.val_before_train','trainer.log_val_generations','trainer.test_freq']

    return {key:values[key] for key in keys}


def provenance():
    return {'revision': REVISION, 'reference_file': REFERENCE,
            'reference_sha256': REFERENCE_SHA256, 'adaptations': {}}
