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


@torch.no_grad()
def _olmo_rotary(self, x, position_ids, layer_type):
    ""
    freq = getattr(self, f'{layer_type}_inv_freq').to(device=x.device, dtype=torch.float32)
    scale = getattr(self, f'{layer_type}_attention_scaling')
    phase = freq[None, None, :] * position_ids.float()[:, :, None]
    angles = torch.cat((phase, phase), dim=-1)
    return angles.cos() * scale, angles.sin() * scale


def configure_actor_rope(model):
    ""
    from types import MethodType
    from transformers.models.granite.modeling_granite import GraniteRotaryEmbedding
    from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    supported = (Qwen3RotaryEmbedding, Qwen2RotaryEmbedding, GraniteRotaryEmbedding, Olmo3RotaryEmbedding)
    modules = [m for m in model.modules() if isinstance(m, supported)]
    if len(modules) != 1:
        raise ValueError('Expected one supported RoPE module')
    module = modules[0]
    if isinstance(module, Olmo3RotaryEmbedding):
        if module.rope_type != {'full_attention': 'yarn', 'sliding_attention': 'default'} or any(
            getattr(module, f'{k}_inv_freq').dtype != torch.float32 for k in module.layer_types
        ):
            raise ValueError('Expected Olmo3 YaRN and sliding attention with FP32 inverse frequencies')
        module.forward = MethodType(_olmo_rotary, module)
    else:
        if module.rope_type != 'default' or module.inv_freq.dtype != torch.float32:
            raise ValueError('Expected default RoPE with FP32 inverse frequencies')
        module.forward = MethodType(_outer_rotary, module)
