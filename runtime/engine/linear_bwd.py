""
from math import prod

import torch


def dense_linear_backward(input, grad_output, weight, output_mask):
    rows = prod(input.shape[:-1])
    grad_rows = grad_output.reshape(rows, weight.shape[0])
    grad_input = grad_rows.mm(weight).reshape_as(input) if output_mask[0] else None
    grad_weight = grad_rows.t().mm(input.reshape(rows, weight.shape[1])) if output_mask[1] else None
    grad_bias = grad_rows.sum(dim=0) if output_mask[2] else None
    return grad_input, grad_weight, grad_bias


def register_missing_cuda_linear_backward():
    has_kernel = torch._C._dispatch_has_kernel_for_dispatch_key
    if not has_kernel('aten::linear', 'CUDA') or has_kernel('aten::linear_backward', 'CUDA'):
        return None



    library = torch.library.Library('aten', 'IMPL')
    library.impl('linear_backward', dense_linear_backward, 'CUDA')
    return library


@torch.no_grad()
def _outer_rotary(self, x, position_ids):
    ""
    phase = self.inv_freq.float()[None, None, :] * position_ids.float()[:, :, None]
    angles = torch.cat((phase, phase), dim=-1)
    return (angles.cos() * self.attention_scaling).to(x.dtype), (angles.sin() * self.attention_scaling).to(x.dtype)


def configure_actor_rope(model):
    ""
    from types import MethodType
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    modules = [m for m in model.modules() if isinstance(m, Qwen3RotaryEmbedding)]
    if len(modules) != 1 or modules[0].rope_type != 'default' or modules[0].inv_freq.dtype != torch.float32:
        raise ValueError('Expected one default Qwen3 RoPE module with FP32 inverse frequencies')
    modules[0].forward = MethodType(_outer_rotary, modules[0])
