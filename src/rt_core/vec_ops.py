""

import math

import torch


_UNIT_OPERATORS = (
    "op_a",
    "op_e",
    "op_f",
    "op_g",
    "op_h",
    "op_i",
    "op_j",
    "op_m",
    "op_k",
    "op_l",
    "op_n",
    "op_o",
)


def validate_operator(operator, strength):
    if operator not in ("op_b", *_UNIT_OPERATORS):
        raise ValueError("Unknown transform operator")
    if isinstance(strength, bool) or not math.isfinite(strength) or strength < 0 or (operator in _UNIT_OPERATORS and strength > 1):
        raise ValueError("OpA alpha must be in [0,1]; additive strength must be nonnegative")


def op_m(hidden, axis, beta):
    ""




    validate_operator("op_m", beta)
    if beta == 0:
        return hidden
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    eps = torch.finfo(dtype).eps
    h = hidden.to(dtype)
    axis = axis.to(h)
    axis_norm = axis.norm(dim=-1, keepdim=True)
    v = axis / axis_norm.clamp_min(eps)
    norm = h.norm(dim=-1, keepdim=True)
    x = h / norm.clamp_min(eps)
    z = (x * v).sum(dim=-1, keepdim=True).clamp(-1, 1)
    residual = x - z * v
    length = residual.norm(dim=-1, keepdim=True)
    new_z = z * (1 - beta)
    new_length = (1 - new_z.square()).clamp_min(0).sqrt()
    moved = norm * (new_z * v + residual * (new_length / length.clamp_min(eps)))
    active = (z < 0) & (axis_norm > eps) & (norm > eps) & (length > eps)
    return torch.where(active, moved, h).to(hidden.dtype)


def op_l(hidden, mu_t, mu_s, alpha, kappa=30.0):
    ""







    validate_operator("op_l", alpha)
    if isinstance(kappa, bool) or not math.isfinite(kappa) or kappa < 0:
        raise ValueError("OpL gain must be finite and nonnegative")
    if alpha == 0 or kappa == 0:
        return hidden
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    eps = torch.finfo(dtype).eps
    h = hidden.to(dtype)
    t = mu_t.to(device=h.device, dtype=dtype)
    s = mu_s.to(device=h.device, dtype=dtype)
    tn, sn = t.norm(), s.norm()
    if not torch.isfinite(tn) or not torch.isfinite(sn) or float(tn) <= eps or float(sn) <= eps:
        return hidden
    u_t = t / tn
    u_s = s / sn
    chord = u_s - u_t
    chord_norm = chord.norm()
    if not torch.isfinite(chord_norm) or float(chord_norm) < 1e-8:
        return hidden
    axis = chord / chord_norm
    theta = 2.0 * torch.atan2(chord_norm, (u_s + u_t).norm())
    h_norm = h.norm(dim=-1, keepdim=True)
    valid_h = h_norm > eps
    u_h = h / h_norm.clamp_min(eps)
    margin = (u_h * (-chord)).sum(dim=-1, keepdim=True)
    p_t = torch.sigmoid(float(kappa) * margin)
    w = (2.0 * p_t - 1.0).clamp_min(0.0)
    phi = torch.acos((u_h * axis).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0))
    fraction = (float(alpha) * w * theta / phi.clamp_min(eps)).clamp(0.0, 1.0)
    fraction = torch.where(valid_h & (w > 0), fraction, torch.zeros_like(fraction))
    return slerp(hidden, axis, fraction)


def op_n(hidden, gate_vec, theta_target, alpha):
    ""










    validate_operator("op_n", alpha)
    if alpha == 0:
        return hidden
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    eps = torch.finfo(dtype).eps
    h = hidden.to(dtype)
    gv = gate_vec.to(device=h.device, dtype=dtype)
    tt = theta_target.to(device=h.device, dtype=dtype)
    gv_norm = gv.norm()
    theta = tt.norm()
    if (not torch.isfinite(gv_norm) or not torch.isfinite(theta)
            or float(gv_norm) <= eps or float(theta) <= eps):
        return hidden
    v_perp = tt / theta
    h_norm = h.norm(dim=-1, keepdim=True)
    valid_h = h_norm > eps
    u_h = h / h_norm.clamp_min(eps)
    kappa_margin = (u_h * gv).sum(dim=-1, keepdim=True)
    p_t = torch.sigmoid(kappa_margin)
    w = (2.0 * p_t - 1.0).clamp_min(0.0)
    phi = torch.acos((u_h * v_perp).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0))
    fraction = (float(alpha) * w * theta / phi.clamp_min(eps)).clamp(0.0, 1.0)
    fraction = torch.where(valid_h & (w > 0), fraction, torch.zeros_like(fraction))
    return slerp(hidden, v_perp, fraction)


def op_o(hidden, mu_src, mu_dst, alpha, kappa=30.0, beta=0.0):
    ""








    validate_operator("op_o", alpha)
    if isinstance(kappa, bool) or not math.isfinite(kappa) or kappa < 0:
        raise ValueError("OpL gain must be finite and nonnegative")
    if alpha == 0 or kappa == 0:
        return hidden
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    eps = torch.finfo(dtype).eps
    h = hidden.to(dtype)
    src = mu_src.to(device=h.device, dtype=dtype)
    dst = mu_dst.to(device=h.device, dtype=dtype)
    sn, dn = src.norm(), dst.norm()
    if not torch.isfinite(sn) or not torch.isfinite(dn) or float(sn) <= eps or float(dn) <= eps:
        return hidden
    u_src = src / sn
    u_dst = dst / dn
    if not torch.isfinite((u_dst - u_src).norm()) or float((u_dst - u_src).norm()) < 1e-8:
        return hidden
    h_norm = h.norm(dim=-1, keepdim=True)
    valid_h = h_norm > eps
    u_h = h / h_norm.clamp_min(eps)
    margin = (u_h * (u_src - u_dst)).sum(dim=-1, keepdim=True)
    delta = torch.tanh(0.5 * float(kappa) * margin)
    fraction = (float(alpha) * delta).clamp(0.0, 1.0)
    fraction = torch.where(valid_h & (delta > float(beta)), fraction, torch.zeros_like(fraction))
    return slerp(hidden, u_dst, fraction)


def slerp(hidden, direction, alpha):
    ""






    is_tensor_alpha = isinstance(alpha, torch.Tensor)
    if is_tensor_alpha:
        if not torch.isfinite(alpha).all() or bool((alpha < 0).any()) or bool((alpha > 1).any()):
            raise ValueError("OpA tensor alpha must be finite and in [0,1]")
        if not bool((alpha > 0).any()):
            return hidden
    else:
        validate_operator("op_a", alpha)
        if alpha == 0:
            return hidden
    if hidden.shape[-1] < 2:
        raise ValueError("OpA needs at least two hidden dimensions")
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    h = hidden.to(dtype)
    v = direction.to(device=hidden.device, dtype=dtype)
    hn, vn = h.norm(dim=-1, keepdim=True), v.norm(dim=-1, keepdim=True)
    eps = torch.finfo(dtype).eps
    valid = (hn > eps) & (vn > eps)
    u, target = h / hn.clamp_min(eps), v / vn.clamp_min(eps)
    dot = (u * target).sum(-1, keepdim=True).clamp(-1, 1)

    dot = torch.where(valid, dot, torch.ones_like(dot))
    tangent = target - dot * u
    tangent_norm = tangent.norm(dim=-1, keepdim=True)
    basis = torch.nn.functional.one_hot(u.abs().argmin(-1), h.shape[-1]).to(dtype)
    fallback = basis - (basis * u).sum(-1, keepdim=True) * u
    fallback = fallback / fallback.norm(dim=-1, keepdim=True).clamp_min(eps)
    tangent_unit = torch.where(tangent_norm > eps, tangent / tangent_norm.clamp_min(eps), fallback)
    alpha_val = alpha.to(device=hidden.device, dtype=dtype) if is_tensor_alpha else alpha
    angle = torch.atan2(tangent_norm, dot) * alpha_val
    rotated = (angle.cos() * u + angle.sin() * tangent_unit) * hn
    rotated = rotated * hn / rotated.norm(dim=-1, keepdim=True).clamp_min(eps)
    unchanged = ~valid | ((tangent_norm <= eps) & (dot >= 0))
    if is_tensor_alpha:
        unchanged = unchanged | (alpha_val <= 0)
    return torch.where(unchanged, h, rotated).to(hidden.dtype)


def transform(hidden, vector, strength=1.0, operator="op_b"):
    validate_operator(operator, strength)
    if strength == 0:
        return hidden
    if operator == "op_m":
        return op_m(hidden, vector, strength)
    if operator == "op_a":
        return slerp(hidden, vector, strength)
    return hidden + vector.to(hidden) * strength
