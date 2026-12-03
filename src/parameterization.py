"""Exact interior conversions for z_t=t*x+(1-t)*epsilon, v=x-epsilon.

No denominator clipping. Callers must supply 0<t<1 for direct x/epsilon
conversion to velocity; endpoint handling belongs to the solver/time law.
"""
import torch


def _time(t, z):
    t = torch.as_tensor(t, device=z.device, dtype=z.dtype)
    return t[:, None] if t.ndim == 1 else t


def interpolate(x, noise, t):
    t = _time(t, x)
    return t*x+(1-t)*noise


def to_velocity(output, z, t, target):
    t = _time(t, z)
    if target == "x":
        return (output-z)/(1-t)
    if target == "epsilon":
        return (z-output)/t
    if target == "v":
        return output
    raise ValueError(f"Unknown direct target: {target}")


def from_velocity(v, z, t, target):
    t = _time(t, z)
    if target == "x":
        return z+(1-t)*v
    if target == "epsilon":
        return z-t*v
    if target == "v":
        return v
    raise ValueError(f"Unknown direct target: {target}")
