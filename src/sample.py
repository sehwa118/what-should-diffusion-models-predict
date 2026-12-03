"""Finite-interval full-D ODE integration; no denoising/projection at end."""
import torch


@torch.no_grad()
def integrate(field, z0, steps=50, delta=1e-3, method="heun", callback=None):
    """Return final state. callback(step, time, full_state) may record projections.

    Gaussian z0 approximates the marginal at delta. End at 1-delta. Heun
    performs exactly 2*steps field evaluations; Euler performs steps. Only
    current states are held, so no full-D trajectory is allocated.
    """
    if steps < 1 or not isinstance(steps, int) or not 0 < delta < .5:
        raise ValueError("Require positive integer steps and 0 < delta < .5")
    if method not in ("euler", "heun"):
        raise ValueError("Unknown solver")
    z = z0.clone()
    times = torch.linspace(delta, 1-delta, steps+1, device=z.device, dtype=z.dtype)
    if callback:
        callback(0, float(times[0]), z)
    for i in range(steps):
        t, t_next = times[i], times[i+1]
        dt = t_next-t
        f = field(z, t)
        predictor = z+dt*f
        z = predictor if method == "euler" else z+.5*dt*(f+field(predictor, t_next))
        if callback:
            callback(i+1, float(t_next), z)
    return z
