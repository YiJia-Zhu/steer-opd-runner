""





from rt_core.vec_ops import (
    slerp,
    op_m,
    op_l,
    op_n,
    op_o,
    validate_operator,
)


ALGORITHM = "rt_op_01"
ALGO_OP_02 = "rt_op_02"
ALGO_OP_03 = "rt_op_03"
ALGO_OP_04 = "rt_op_04"
ALGO_OP_05 = "rt_op_05"
ALGO_OP_06 = "rt_op_06"
ALGO_OP_07 = "rt_op_07"
ALGO_OP_11 = "rt_op_11"
ALGO_OP_08 = "rt_op_08"
ALGO_OP_09 = "rt_op_09"
ALGO_OP_10 = "rt_op_10"
ALGO_OP_12 = "rt_op_12"
ALGO_OP_13 = "rt_op_13"


def register():
    ""
    try:
        from vllm.model_hooks.steering.algorithms.base import BaseSteerVectorAlgorithm
        from vllm.model_hooks.steering.algorithms.registry import ALGORITHM_REGISTRY
        from vllm.model_hooks.steering.capabilities import ALGORITHM_CAPABILITIES, AlgorithmCapabilities
    except ImportError:
        return False
    if ALGORITHM in ALGORITHM_REGISTRY:
        if not getattr(ALGORITHM_REGISTRY[ALGORITHM], "_rt_op_01_flag", False):
            raise RuntimeError("A different plugin already owns the project OpA algorithm name")
    else:
        class OpAHandler(BaseSteerVectorAlgorithm):
            graph_family = None
            _rt_op_01_flag = True

            def set_payload(self, payload, scale_factor=1.0):
                validate_operator("op_a", float(scale_factor))
                if payload is None:
                    raise ValueError("OpA needs a direction payload")


                self.payload = payload
                self.alpha = float(scale_factor)

            def _transform(self, hidden_state, params):
                return slerp(hidden_state, params, self.alpha)

        ALGORITHM_REGISTRY[ALGORITHM] = OpAHandler
        ALGORITHM_CAPABILITIES[ALGORITHM] = AlgorithmCapabilities("direction", "none")

    if ALGO_OP_02 in ALGORITHM_REGISTRY:
        if not getattr(ALGORITHM_REGISTRY[ALGO_OP_02], "_rt_op_02_flag", False):
            raise RuntimeError("A different plugin already owns the project OpC algorithm name")
    else:
        class OpCHandler(BaseSteerVectorAlgorithm):
            graph_family = None
            _rt_op_02_flag = True

            def set_payload(self, payload, scale_factor=1.0):
                validate_operator("op_b", float(scale_factor))
                if payload is None:
                    raise ValueError("OpC needs a direction payload")
                self.payload = payload
                self.alpha = float(scale_factor)

            def _transform(self, hidden_state, params):
                if self.alpha == 0:
                    return hidden_state
                values = hidden_state.float()
                return (values + (self.alpha * values.norm(dim=-1, keepdim=True)) * params.to(values)).to(hidden_state.dtype)

        ALGORITHM_REGISTRY[ALGO_OP_02] = OpCHandler
        ALGORITHM_CAPABILITIES[ALGO_OP_02] = AlgorithmCapabilities("direction", "none")

    if ALGO_OP_03 in ALGORITHM_REGISTRY:
        if not getattr(ALGORITHM_REGISTRY[ALGO_OP_03], "_rt_op_03_flag", False):
            raise RuntimeError("A different plugin already owns the project OpE algorithm name")
    else:
        import torch

        class OpEHandler(BaseSteerVectorAlgorithm):
            graph_family = None
            _rt_op_03_flag = True

            def set_payload(self, payload, scale_factor=1.0):
                validate_operator("op_a", float(scale_factor))
                if not isinstance(payload, dict) or "h1" not in payload or "h2" not in payload:
                    raise ValueError("OpE needs a ConceptPair payload with h1 (mu_T) and h2 (mu_S)")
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

        ALGORITHM_REGISTRY[ALGO_OP_03] = OpEHandler
        ALGORITHM_CAPABILITIES[ALGO_OP_03] = AlgorithmCapabilities("concept_pair", "none")

    def _reg_unit_op(algo_name, marker_attr, mode):
        if algo_name in ALGORITHM_REGISTRY:
            if not getattr(ALGORITHM_REGISTRY[algo_name], marker_attr, False):
                raise RuntimeError(f"A different plugin already owns {algo_name}")
            return
        import torch

        class _OpUnitHandler(BaseSteerVectorAlgorithm):
            graph_family = None

            def set_payload(self, payload, scale_factor=1.0):
                validate_operator("op_a", float(scale_factor))
                if not isinstance(payload, dict) or "h1" not in payload or "h2" not in payload:
                    raise ValueError(f"{algo_name} needs a ConceptPair payload with h1 (mu_T) and h2 (mu_S)")
                self.payload = payload
                self.alpha = float(scale_factor)

            def _transform(self, hidden_state, params):
                if self.alpha == 0:
                    return hidden_state
                dtype = torch.float64 if hidden_state.dtype == torch.float64 else torch.float32
                h = hidden_state.to(dtype)
                mu_t = params["h1"].to(device=h.device, dtype=dtype)
                mu_s = params["h2"].to(device=h.device, dtype=dtype)
                eps = torch.finfo(dtype).eps
                u_h = h / h.norm(dim=-1, keepdim=True).clamp_min(eps)
                u_t = mu_t / mu_t.norm().clamp_min(eps)
                u_s = mu_s / mu_s.norm().clamp_min(eps)
                diff_u = u_s - u_t
                norm_du = diff_u.norm()
                if not torch.isfinite(norm_du) or float(norm_du) < 1e-8:
                    return hidden_state
                v_u = diff_u / norm_du
                z = ((u_s - u_h) * v_u).sum(dim=-1, keepdim=True) / norm_du
                if mode == "clamp":
                    w = z.clamp(0.0, 1.0)
                else:
                    z_pos = z.clamp_min(0.0)
                    w = (2.0 * z_pos) / (1.0 + z_pos * z_pos)
                    if mode == "bridge2":
                        w = w * w
                alpha_t = (w * self.alpha).clamp(0.0, 1.0)
                return slerp(hidden_state, v_u, alpha_t)

        setattr(_OpUnitHandler, marker_attr, True)
        ALGORITHM_REGISTRY[algo_name] = _OpUnitHandler
        ALGORITHM_CAPABILITIES[algo_name] = AlgorithmCapabilities("concept_pair", "none")

    _reg_unit_op(ALGO_OP_04, "_rt_op_04_flag", "clamp")
    _reg_unit_op(ALGO_OP_05, "_rt_op_05_flag", "bridge")
    _reg_unit_op(ALGO_OP_06, "_rt_op_06_flag", "bridge2")

    def _reg_gate_op(algo_name, marker_attr, *, target_mode, gate_mode, kappa=30.0):
        ""







        if algo_name in ALGORITHM_REGISTRY:
            if not getattr(ALGORITHM_REGISTRY[algo_name], marker_attr, False):
                raise RuntimeError(f"A different plugin already owns {algo_name}")
            return
        import torch

        class _OpGateHandler(BaseSteerVectorAlgorithm):
            graph_family = None

            def set_payload(self, payload, scale_factor=1.0):
                validate_operator("op_a", float(scale_factor))
                if not isinstance(payload, dict) or "h1" not in payload or "h2" not in payload:
                    raise ValueError(f"{algo_name} needs a ConceptPair payload with h1 (mu_T) and h2 (mu_S)")
                self.payload = payload
                self.alpha = float(scale_factor)

            def _transform(self, hidden_state, params):
                if self.alpha == 0:
                    return hidden_state
                if target_mode == "lda_theta_proj_axis":

                    return op_n(hidden_state, params["h1"], params["h2"], self.alpha)
                dtype = torch.float64 if hidden_state.dtype == torch.float64 else torch.float32
                h = hidden_state.to(dtype)
                mu_t = params["h1"].to(device=h.device, dtype=dtype)
                mu_s = params["h2"].to(device=h.device, dtype=dtype)
                eps = torch.finfo(dtype).eps
                u_h = h / h.norm(dim=-1, keepdim=True).clamp_min(eps)
                u_t = mu_t / mu_t.norm().clamp_min(eps)
                u_s = mu_s / mu_s.norm().clamp_min(eps)
                diff_u = u_s - u_t
                norm_du = diff_u.norm()
                if not torch.isfinite(norm_du) or float(norm_du) < 1e-8:
                    return hidden_state
                if target_mode == "op_l_target":

                    dyn_kappa = float(mu_t.norm().item())
                    if not torch.isfinite(mu_t.norm()) or dyn_kappa <= 0.0:
                        return hidden_state
                    return op_l(hidden_state, mu_t, mu_s, self.alpha, kappa=dyn_kappa)
                if target_mode == "lda_proto":

                    dyn_kappa = float(mu_t.norm().item())
                    if not torch.isfinite(mu_t.norm()) or dyn_kappa <= 0.0:
                        return hidden_state
                    return op_o(hidden_state, mu_t, mu_s, self.alpha, kappa=dyn_kappa)
                if target_mode == "op_m_target":
                    return op_m(hidden_state, diff_u, self.alpha)

                margin = (u_h * (u_t - u_s)).sum(dim=-1, keepdim=True)
                p_t = torch.sigmoid(float(kappa) * margin)
                if gate_mode == "relu":
                    w = (2.0 * p_t - 1.0).clamp_min(0.0)
                else:
                    w = p_t
                alpha_t = (w * self.alpha).clamp(0.0, 1.0)
                target = u_s if target_mode == "proto" else (diff_u / norm_du)
                return slerp(hidden_state, target, alpha_t)

        setattr(_OpGateHandler, marker_attr, True)
        ALGORITHM_REGISTRY[algo_name] = _OpGateHandler
        ALGORITHM_CAPABILITIES[algo_name] = AlgorithmCapabilities("concept_pair", "none")

    _reg_gate_op(
        ALGO_OP_07, "_rt_op_07_flag",
        target_mode="proto", gate_mode="relu", kappa=30.0,
    )
    _reg_gate_op(
        ALGO_OP_11, "_rt_op_11_flag",
        target_mode="op_m_target", gate_mode=None,
    )
    _reg_gate_op(
        ALGO_OP_08, "_rt_op_08_flag",
        target_mode="axis", gate_mode="relu", kappa=30.0,
    )
    _reg_gate_op(
        ALGO_OP_09, "_rt_op_09_flag",
        target_mode="axis", gate_mode="soft", kappa=30.0,
    )
    _reg_gate_op(
        ALGO_OP_10, "_rt_op_10_flag",
        target_mode="op_l_target", gate_mode="relu", kappa=None,
    )
    _reg_gate_op(
        ALGO_OP_12, "_rt_op_12_flag",
        target_mode="lda_theta_proj_axis", gate_mode="relu", kappa=None,
    )
    _reg_gate_op(
        ALGO_OP_13, "_rt_op_13_flag",
        target_mode="lda_proto", gate_mode="relu", kappa=None,
    )
    return True
