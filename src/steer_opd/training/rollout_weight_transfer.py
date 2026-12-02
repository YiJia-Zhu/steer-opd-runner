"""Stream current FSDP weights to the A100 over a separate two-GPU NCCL group."""

import torch
from verl.checkpoint_engine import CheckpointEngine, CheckpointEngineRegistry
from verl.utils.net_utils import get_free_port
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.utils import StatelessProcessGroup


BACKEND = 'steer_opd_a100'
HOST = '127.0.0.1'


@CheckpointEngineRegistry.register(BACKEND)
class A100WeightTransfer(CheckpointEngine):
    def __init__(self, bucket_size, is_master=False):
        self.is_master = is_master
        self.group = None
        self.port = None

    def prepare(self):
        if self.is_master and self.port is None:
            self.port, self.listener = get_free_port(HOST, with_alive_sock=True)
            self.listener.listen()
        return self.port

    @classmethod
    def build_topology(cls, actor_wg_world_size, rollout_world_size, metadata):
        if rollout_world_size != 1 or not metadata[0]:
            raise ValueError('A100 weight sync needs one receiver and a rendezvous on FSDP rank 0')
        return (
            {'rank': [0] + [-1] * (actor_wg_world_size - 1), 'port': [metadata[0]] * actor_wg_world_size},
            {'rank': [1], 'port': [metadata[0]]},
        )

    def init_process_group(self, rank, port):
        self.rank = rank
        if rank < 0 or self.group is not None:
            return
        self.device = torch.device('cuda', torch.cuda.current_device())
        self.group = StatelessProcessGroup.create(
            HOST, port, rank, world_size=2, listen_socket=self.listener if rank == 0 else None,
        )
        self.communicator = PyNcclCommunicator(self.group, device=self.device)
        if self.communicator.disabled:
            raise RuntimeError('The A100 checkpoint NCCL communicator is unavailable')

    def _broadcast(self, tensor):
        stream = torch.cuda.current_stream(self.device)
        self.communicator.broadcast(tensor, src=0, stream=stream)
        stream.synchronize()

    @torch.no_grad()
    async def send_weights(self, weights, global_steps=None):
        # All FSDP ranks must advance the generator because it all-gathers each tensor.
        if self.rank < 0:
            for _ in weights:
                pass
            return
        self.group.broadcast_obj(global_steps, src=0)
        for name, weight in weights:
            tensor = weight.to(self.device).contiguous()
            self.group.broadcast_obj((name, tensor.shape, tensor.dtype), src=0)
            self._broadcast(tensor)
        self.group.broadcast_obj(None, src=0)

    async def receive_weights(self, global_steps=None):
        if self.group.broadcast_obj(None, src=0) != global_steps:
            raise RuntimeError('A100 weight update version differs from the trainer')
        while (metadata := self.group.broadcast_obj(None, src=0)) is not None:
            name, shape, dtype = metadata
            tensor = torch.empty(shape, dtype=dtype, device=self.device)
            self._broadcast(tensor)
            yield name, tensor

    def finalize(self):
        # The communicator is reused. Model parameters are streamed without a persistent buffer.
        pass
