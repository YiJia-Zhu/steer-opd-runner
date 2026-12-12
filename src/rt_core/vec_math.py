""
from contextlib import contextmanager
import torch
from rt_core.vec_ops import transform, validate_operator


def response_prediction_mask(prefix_length, response_length, gates=None, *, device=None):
    if prefix_length < 1 or response_length < 1:
        raise ValueError("Empty prompt/response")
    if gates is None:
        gates = [True] * response_length
    if len(gates) != response_length or any(type(g) is not bool for g in gates):
        raise ValueError("Recorded cal mask must contain one boolean per response token")
    result = torch.zeros((1, prefix_length + response_length - 1), dtype=torch.bool, device=device)
    result[:, prefix_length - 1:] = torch.tensor(gates, dtype=torch.bool, device=device)
    return result


class SteeringController:
    ""

    def __init__(self, layer, vector, alpha, *, operator="op_b"):
        validate_operator(operator, float(alpha))
        if vector.ndim != 1 or not torch.isfinite(vector).all():
            raise ValueError("Calibration vector must be a finite one-dimensional tensor")
        self.vector = vector.detach().clone()
        self.alpha = float(alpha)
        self.operator = operator
        self.nonzero = bool(torch.count_nonzero(self.vector))
        self.mask = None
        self.enabled = False
        self.injected_forwards = 0
        self.handle = layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        if not self.enabled:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        if self.mask is None or tuple(hidden.shape[:2]) != tuple(self.mask.shape):
            raise RuntimeError("Calibration prediction mask does not match decoder states")
        if hidden.shape[-1] != self.vector.numel():
            raise RuntimeError("Calibration vector width does not match the student")
        self.injected_forwards += 1
        if self.alpha == 0 or not self.nonzero:
            return output
        if self.operator == "op_b":
            delta = self.vector.to(device=hidden.device, dtype=hidden.dtype) * self.alpha
            steered = hidden + self.mask.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(-1) * delta
        else:
            changed = transform(hidden, self.vector, self.alpha, self.operator)
            steered = torch.where(self.mask.to(device=hidden.device).unsqueeze(-1), changed, hidden)
        return (steered, *output[1:]) if isinstance(output, tuple) else steered

    @contextmanager
    def loss_scope(self, mask=None):
        if self.enabled:
            raise RuntimeError("Nested cal scopes are not supported")
        self.mask, self.enabled = mask, True
        try:
            yield self
        finally:
            self.mask, self.enabled = None, False

    def detach(self):
        if self.enabled:
            raise RuntimeError("Cannot detach while forward/backward is active")
        self.handle.remove()
