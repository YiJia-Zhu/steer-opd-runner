"""EasySteer general plugin: register the project's Slerp tensor algorithm.

The fork's registry and authoring capabilities both need the same name.
Use split mode: this plugin does not claim a full-graph Slerp kernel.
"""

from steer_opd.operators import slerp, validate_operator


ALGORITHM = "steer_opd_slerp"
NORM_ADD_ALGORITHM = "steer_opd_norm_add"
DEFICIT_SLERP_ALGORITHM = "steer_opd_deficit_slerp"


def register():
    """Called by vLLM's general-plugin loader in parent and worker processes."""
    try:
        from vllm.model_hooks.steering.algorithms.base import BaseSteerVectorAlgorithm
        from vllm.model_hooks.steering.algorithms.registry import ALGORITHM_REGISTRY
        from vllm.model_hooks.steering.capabilities import ALGORITHM_CAPABILITIES, AlgorithmCapabilities
    except ImportError:
        return False  # Upstream vLLM and the old EasySteer API are not this fork.
    if ALGORITHM in ALGORITHM_REGISTRY:
        if not getattr(ALGORITHM_REGISTRY[ALGORITHM], "_steer_opd_slerp", False):
            raise RuntimeError("A different plugin already owns the project Slerp algorithm name")
    else:
        class SlerpAlgorithm(BaseSteerVectorAlgorithm):
            graph_family = None
            _steer_opd_slerp = True

            def set_payload(self, payload, scale_factor=1.0):
                validate_operator("slerp", float(scale_factor))
                if payload is None:
                    raise ValueError("Slerp needs a direction payload")
                # Scaling v would disappear during unit normalization. Scale is
                # the interpolation angle fraction, kept separately from v.
                self.payload = payload
                self.alpha = float(scale_factor)

            def _transform(self, hidden_state, params):
                return slerp(hidden_state, params, self.alpha)

        ALGORITHM_REGISTRY[ALGORITHM] = SlerpAlgorithm
        ALGORITHM_CAPABILITIES[ALGORITHM] = AlgorithmCapabilities("direction", "none")

    if NORM_ADD_ALGORITHM in ALGORITHM_REGISTRY:
        if not getattr(ALGORITHM_REGISTRY[NORM_ADD_ALGORITHM], "_steer_opd_norm_add", False):
            raise RuntimeError("A different plugin already owns the project NormAdd algorithm name")
    else:
        class NormAddAlgorithm(BaseSteerVectorAlgorithm):
            graph_family = None
            _steer_opd_norm_add = True

            def set_payload(self, payload, scale_factor=1.0):
                validate_operator("additive", float(scale_factor))
                if payload is None:
                    raise ValueError("NormAdd needs a direction payload")
                self.payload = payload
                self.alpha = float(scale_factor)

            def _transform(self, hidden_state, params):
                if self.alpha == 0:
                    return hidden_state
                values = hidden_state.float()
                return (values + (self.alpha * values.norm(dim=-1, keepdim=True)) * params.to(values)).to(hidden_state.dtype)

        ALGORITHM_REGISTRY[NORM_ADD_ALGORITHM] = NormAddAlgorithm
        ALGORITHM_CAPABILITIES[NORM_ADD_ALGORITHM] = AlgorithmCapabilities("direction", "none")

    if DEFICIT_SLERP_ALGORITHM in ALGORITHM_REGISTRY:
        if not getattr(ALGORITHM_REGISTRY[DEFICIT_SLERP_ALGORITHM], "_steer_opd_deficit_slerp", False):
            raise RuntimeError("A different plugin already owns the project DeficitSlerp algorithm name")
    else:
        import torch

        class DeficitSlerpAlgorithm(BaseSteerVectorAlgorithm):
            graph_family = None
            _steer_opd_deficit_slerp = True

            def set_payload(self, payload, scale_factor=1.0):
                validate_operator("slerp", float(scale_factor))
                if not isinstance(payload, dict) or "h1" not in payload or "h2" not in payload:
                    raise ValueError("DeficitSlerp needs a ConceptPair payload with h1 (mu_T) and h2 (mu_S)")
                self.payload = payload
                self.alpha = float(scale_factor)

            def _transform(self, hidden_state, params):
                if self.alpha == 0:
                    return hidden_state
                dtype = torch.float64 if hidden_state.dtype == torch.float64 else torch.float32
                h = hidden_state.to(dtype)
                mu_t = params["h1"].to(device=h.device, dtype=dtype)
                mu_s = params["h2"].to(device=h.device, dtype=dtype)
                diff = mu_s - mu_t
                norm_d = diff.norm()
                if not torch.isfinite(norm_d) or float(norm_d) < 1e-8:
                    return hidden_state
                v = diff / norm_d
                deficit = ((mu_s - h) * v).sum(dim=-1, keepdim=True) / norm_d
                alpha_t = deficit.clamp(0.0, 1.0) * self.alpha
                return slerp(hidden_state, v, alpha_t)

        ALGORITHM_REGISTRY[DEFICIT_SLERP_ALGORITHM] = DeficitSlerpAlgorithm
        ALGORITHM_CAPABILITIES[DEFICIT_SLERP_ALGORITHM] = AlgorithmCapabilities("concept_pair", "none")
    return True
