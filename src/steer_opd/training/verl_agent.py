"""Use the trajectory seed assigned before worker dispatch; evaluation keeps 42."""
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
from steer_opd.training.rollout_logprobs import STOPPED_LENGTH_FIELD
from steer_opd.training.rollout_seeds import MAX_NEW_TOKENS_FIELD, ROLLOUT_GROUP_FIELD, SEED_FIELD
from steer_opd.generation_policy import PRESENCE_FIELD, student_sampling, vllm_repetition_detection


class _RolloutServer:
    """Carry the server's stop information through the single-turn output."""

    def __init__(self, server):
        self.server = server

    async def generate(self, **kwargs):
        group = kwargs['sampling_params'].pop(ROLLOUT_GROUP_FIELD, None)
        if group is not None:
            kwargs['request_id'] = f"{group}:{kwargs['request_id']}"
        output = await self.server.generate(**kwargs)
        output.extra_fields[STOPPED_LENGTH_FIELD] = (
            len(output.token_ids) if output.stop_reason == 'completed' else None
        )
        return output


class TrajectorySeedAgentLoop(SingleTurnAgentLoop):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_manager = _RolloutServer(self.server_manager)

    async def run(self,sampling_params,priority=0,**kwargs):
        if SEED_FIELD not in kwargs:raise ValueError('Missing driver-assigned rollout trajectory seed')
        if PRESENCE_FIELD not in kwargs:raise ValueError('Missing driver-assigned presence penalty')
        sampling = student_sampling({'presence_penalty': kwargs[PRESENCE_FIELD]})
        seed = int(kwargs[SEED_FIELD])
        params = {**sampling_params, **sampling, 'seed': seed,
                  'repetition_detection': vllm_repetition_detection()}
        if ROLLOUT_GROUP_FIELD in kwargs:
            params[ROLLOUT_GROUP_FIELD] = int(kwargs[ROLLOUT_GROUP_FIELD])
        if MAX_NEW_TOKENS_FIELD in kwargs:
            params['max_tokens'] = int(kwargs[MAX_NEW_TOKENS_FIELD])
        result=await super().run(params,priority=priority,**kwargs)
        result.extra_fields[SEED_FIELD]=seed
        result.extra_fields[PRESENCE_FIELD]=sampling['presence_penalty']
        return result
