"""Two vLLM services for the A100 and four RTX 3090s on one node."""

from dataclasses import replace
import os

import ray
import torch
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from verl.checkpoint_engine import CheckpointEngineManager, CheckpointEngineWorker
from verl.utils.net_utils import get_free_port
from verl.utils.ray_utils import auto_await
from verl.workers.rollout.llm_server import LLMServerManager
from verl.workers.rollout.replica import RolloutMode
from verl.workers.rollout.router import GlobalRequestLoadBalancer
from verl.workers.rollout.utils import get_vision_placeholder_token_ids
from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer, vLLMReplica

from steer_opd.training.rollout_seeds import ROLLOUT_GROUP_FIELD


class QuestionSplitRouter(GlobalRequestLoadBalancer):
    def acquire_server(self, request_id):
        group, separator, _ = request_id.partition(':')
        if not separator or group not in ('0', '1') or len(self._servers) != 2:
            raise ValueError('Split OPD rollout requires a request assigned to one of two serving groups')
        address = tuple(self._servers)[int(group)]
        self._inflight_requests[address] += 1
        return address, self._servers[address]


class SplitRolloutWorkerExtension(vLLMColocateWorkerExtension):
    def monkey_patch_model(self, *args, **kwargs):
        # Upstream server initialization patches rank 0 before the all-rank call below.
        if not getattr(self, '_steer_opd_rollout_model_patched', False):
            vLLMColocateWorkerExtension.monkey_patch_model(self, *args, **kwargs)
            self._steer_opd_rollout_model_patched = True


class SplitRolloutServer(vLLMHttpServer):
    def _preprocess_engine_kwargs(self, engine_kwargs):
        super()._preprocess_engine_kwargs(engine_kwargs)
        # The upstream CLI builder skips None, so vLLM derives both limits.
        engine_kwargs.update(max_num_seqs=None, max_num_batched_tokens=None)

    def _get_worker_extension_cls(self):
        return 'steer_opd.training.split_rollout.SplitRolloutWorkerExtension'

    def _dp_rank_for_session(self, session_id):
        # OPD is single-turn, allowing native vLLM load balancing between the 3090 ranks.
        return None

    async def run_server(self, args):
        await super().run_server(args)
        if self.config.data_parallel_size > 1:
            await self.collective_rpc('monkey_patch_model', kwargs={
                'vocab_size': len(self.model_config.tokenizer),
                'banned_token_ids': get_vision_placeholder_token_ids(self.model_config.processor),
            })

    async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
        if self.config.data_parallel_size == 1:
            return await super().collective_rpc(method, timeout, args, kwargs)
        results = await self.engine.engine_core.call_utility_all_async(
            'collective_rpc', method, timeout, args, kwargs,
        )
        return [result for rank_results in results for result in rank_results]

    async def _sleep_hybrid(self):
        # The pinned vLLM sleep RPC otherwise only reaches the first EngineCore.
        await self.engine.engine_core.call_utility_all_async('sleep', self._resolve_sleep_level(), 'wait')
        await self.engine.engine_core.call_utility_all_async('reset_encoder_cache')
        if not await self.engine.is_sleeping():
            raise RuntimeError('Rollout did not release all GPU ranks')

    async def release_kv_cache(self):
        # The A100 is already asleep at this synchronous weight-update boundary.
        if self.replica_rank != 1 or not await self.engine.is_sleeping():
            raise RuntimeError('A100 rollout must be asleep before receiving the next student weights')
        await self.engine.wake_up(tags=['weights'])

    async def wake_up(self, tags=None):
        await super().wake_up(tags)
        if tags != ['weights'] and await self.engine.is_sleeping():
            raise RuntimeError('Rollout did not restore all GPU ranks')

    async def resume_kv_cache(self):
        await super().resume_kv_cache()
        if await self.engine.is_sleeping():
            raise RuntimeError('A100 rollout did not restore its KV cache')

    async def generate(self, *args, **kwargs):
        output = await super().generate(*args, **kwargs)
        output.extra_fields[ROLLOUT_GROUP_FIELD] = self.replica_rank
        return output


class SplitRolloutReplica(vLLMReplica):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(SplitRolloutServer)


class A100CheckpointWorker(CheckpointEngineWorker):
    def __init__(self, config, model_config, gpu_uuid, replica_rank):
        address = '127.0.0.1'
        port, _ = get_free_port(address)
        # The A100 is reserved by the outer admission, outside the four Ray GPU slots.
        self.gpu_uuid = gpu_uuid
        self._setup_env_cuda_visible_devices()
        os.environ.update(
            RANK='0', WORLD_SIZE='1', LOCAL_RANK='0',
            LOCAL_WORLD_SIZE='1', RAY_LOCAL_WORLD_SIZE='1', MASTER_ADDR=address, MASTER_PORT=str(port),
            DIST_INIT_METHOD=f'tcp://{address}:{port}',
        )
        torch.cuda.set_device(0)
        super().__init__(config, model_config, replica_rank=replica_rank)

    def _setup_env_cuda_visible_devices(self):
        # This worker has no Ray accelerator ID, so only the admitted UUID is valid.
        if os.environ.get('CUDA_VISIBLE_DEVICES') != self.gpu_uuid:
            raise RuntimeError('A100 checkpoint worker visibility differs from the whole-job admission')


class A100RolloutReplica(SplitRolloutReplica):
    async def launch_on_admitted_gpu(self, gpu_uuid):
        node_id = ray.get_runtime_context().get_node_id()
        scheduler = NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
        env_vars = {**self._get_server_env_vars([node_id]), 'CUDA_VISIBLE_DEVICES': gpu_uuid}
        self.workers = [ray.remote(A100CheckpointWorker).options(
            scheduling_strategy=scheduler, num_cpus=1, num_gpus=0,
            runtime_env={'env_vars': env_vars},
        ).remote(self.config, self.model_config, gpu_uuid, self.replica_rank)]
        # Account for this replica in the regular veRL sleep/wake path.
        self.rollout_mode = RolloutMode.HYBRID
        server = self.server_class.options(
            scheduling_strategy=scheduler, num_gpus=0, name=f'vllm_server_{self.replica_rank}_0',
            runtime_env={'env_vars': env_vars},
            max_concurrency=self.config.ray_actor_max_concurrency,
        ).remote(self.config, self.model_config, self.rollout_mode, self.workers,
                 self.replica_rank, 0, 1, 1, gpu_uuid)
        await server.launch_server.remote()
        address, port = await server.get_server_address.remote()
        self.servers = [server]
        self._server_handle = server
        self._server_address = f'[{address}]:{port}' if ':' in address else f'{address}:{port}'


class SplitRolloutManager(LLMServerManager):
    rollout_replica_class = SplitRolloutReplica

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, load_balancer_cls=QuestionSplitRouter)

    async def _initialize_llm_servers(self, start_rank=None):
        await super()._initialize_llm_servers(start_rank)
        if len(self.rollout_replicas) != 1 or self.rollout_replicas[0].world_size != 4:
            raise RuntimeError('The 3090 rollout service must contain exactly four native DP ranks')
        admission = self.config.steer_opd.shared_admission
        gpu_uuid = admission.teacher_gpu_uuid
        if gpu_uuid != admission.gpu_uuids[0] or gpu_uuid in admission.gpu_uuids[1:]:
            raise RuntimeError('A100 rollout requires the separately admitted teacher GPU')
        config = replace(self.rollout_replicas[0].config, data_parallel_size=1)
        a100 = A100RolloutReplica(1, config, self.model_config, gpus_per_node=1)
        await a100.launch_on_admitted_gpu(gpu_uuid)
        self.rollout_replicas.append(a100)
        self.server_handles.append(a100.server_handle)
        self.server_addresses.append(a100.server_address)


class SplitCheckpointManager(CheckpointEngineManager):
    def __init__(self, config, actor_wg, replicas):
        if [replica.replica_rank for replica in replicas] != [0, 1]:
            raise ValueError('Split checkpoint sync requires the 3090 and A100 rollout services in order')
        super().__init__(replace(config, backend='naive'), actor_wg, replicas)
        self.a100_checkpoint = CheckpointEngineManager(config, actor_wg, replicas[1:])

    @auto_await
    async def update_weights(self, global_steps=None):
        # Send to the A100 first, while the 3090 inference allocations are still released.
        await self.a100_checkpoint.update_weights(global_steps)
        return await super().update_weights(global_steps)
