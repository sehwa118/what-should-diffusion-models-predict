"""Online spiral samples, fixed geometry, and independent random streams."""
from dataclasses import asdict, dataclass
import math

import torch


@dataclass(frozen=True)
class SpiralConfig:
    theta_min: float = 0.0
    theta_max: float = 4 * math.pi
    a: float = 0.2
    b: float = 0.15
    sigma_data: float = 0.02


class Spiral:
    """Uniform angle, isotropic 2D thickness, analytic population normalization.

    The centered distribution has E||u||²=2, including thickness. Constants
    are independent of batches, training seed, and observation dimension.
    """

    def __init__(self, config=None):
        self.config = config if isinstance(config, SpiralConfig) else SpiralConfig(**(config or {}))
        c = self.config
        if c.theta_max <= c.theta_min or c.sigma_data < 0:
            raise ValueError("Invalid spiral interval or thickness")
        lo, hi = c.theta_min, c.theta_max
        def primitive(t):
            return ((c.a + c.b*t)*math.sin(t) + c.b*math.cos(t),
                    -(c.a + c.b*t)*math.cos(t) + c.b*math.sin(t))
        p, q = primitive(lo), primitive(hi)
        self.center = tuple((q[i]-p[i])/(hi-lo) for i in range(2))
        r2 = c.a**2 + c.a*c.b*(lo+hi) + c.b**2*(hi**2+hi*lo+lo**2)/3
        variance = r2 - sum(x*x for x in self.center) + 2*c.sigma_data**2
        if variance <= 0:
            raise ValueError("Spiral must have positive population variance")
        self.scale = math.sqrt(variance/2)

    def curve(self, theta):
        c = self.config
        r = c.a+c.b*theta
        raw = torch.stack((r*theta.cos(), r*theta.sin()), dim=-1)
        return (raw-raw.new_tensor(self.center))/self.scale

    def sample(self, n, generator, device="cpu", dtype=torch.float32):
        c = self.config
        theta = torch.rand(n, generator=generator, device=device, dtype=dtype)
        theta = c.theta_min+(c.theta_max-c.theta_min)*theta
        eta = torch.randn(n, 2, generator=generator, device=device, dtype=dtype)
        return self.curve(theta)+(c.sigma_data/self.scale)*eta

    def metadata(self):
        return {"config": asdict(self.config), "center": list(self.center), "scale": self.scale,
                "angle_sampling": "uniform", "normalization": "analytic population coordinate RMS = 1"}


def embedding(dimension, seed=7000, device="cpu", dtype=torch.float32):
    """Generate on CPU in float64 so every target/device uses the same P."""
    if dimension < 2:
        raise ValueError("Observation dimension must be at least two")
    g = torch.Generator(device="cpu").manual_seed(seed + dimension)
    a = torch.randn(dimension, 2, generator=g, dtype=torch.float64)
    q, r = torch.linalg.qr(a, mode="reduced")
    q = q * torch.where(r.diag() < 0, -1.0, 1.0)
    return q.to(device=device, dtype=dtype)


class RNGStreams:
    """Streams are independent of direct target; persist all generator states."""
    NAMES = ("initialization", "data", "noise", "time", "validation", "sampling", "projection", "test")

    def __init__(self, seed=0, device="cpu"):
        self.generators = {name: torch.Generator(device=device).manual_seed(seed + 1009*(i+1))
                           for i, name in enumerate(self.NAMES)}

    def __getitem__(self, name):
        return self.generators[name]

    def state_dict(self):
        return {k: v.get_state() for k, v in self.generators.items()}

    def load_state_dict(self, state):
        if set(state) != set(self.generators):
            raise ValueError("Checkpoint random streams do not match")
        for k, v in state.items():
            self.generators[k].set_state(v.cpu())


def sample_times(n, generator, mu=-0.8, sigma=0.8, delta=1e-3, device="cpu", dtype=torch.float32, distribution="logit_normal"):
    """Conditional logit-normal (legacy default) or uniform on the same interval.

    No clamping. mu/sigma are inactive for uniform; all streams stay explicit.
    """
    if not 0 < delta < .5:
        raise ValueError("Require 0 < delta < .5")
    if distribution == "uniform":
        return delta + (1-2*delta)*torch.rand((n, 1), generator=generator, device=device, dtype=dtype)
    if distribution != "logit_normal":
        raise ValueError(f"Unknown time distribution: {distribution}")
    if sigma <= 0:
        raise ValueError("Require sigma > 0 for logit-normal")
    result = torch.empty(n, 1, device=device, dtype=dtype)
    pending = torch.arange(n, device=device)
    while pending.numel():
        values = torch.sigmoid(mu + sigma*torch.randn(pending.numel(), generator=generator, device=device, dtype=dtype))
        ok = (values >= delta) & (values <= 1-delta)
        result[pending[ok], 0] = values[ok]
        pending = pending[~ok]
    return result
