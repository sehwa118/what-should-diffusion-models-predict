"""Five-linear-layer baseline: no input bypass or geometry access."""
import math
import torch
from torch import nn


class PredictionMLP(nn.Module):
    def __init__(self, dimension, width=256, time_dim=32, depth=5, seed=0, time_max_period=10000):
        super().__init__()
        if time_dim < 2 or time_dim % 2 or depth != 5 or width < 1 or dimension < 2 or time_max_period <= 0:
            raise ValueError("Require D>=2, positive width/period, even time_dim>=2, depth=5")
        self.dimension = dimension
        frequencies = torch.exp(-math.log(time_max_period)*torch.arange(time_dim//2)/(time_dim//2))
        self.register_buffer("frequencies", frequencies)
        # Explicit initialization: PyTorch Linear's kaiming_uniform_(a=sqrt(5)),
        # bias uniform(-1/sqrt(fan_in),1/sqrt(fan_in)). Isolated global CPU RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            layers = [nn.Linear(dimension+time_dim, width), nn.ReLU()]
            for _ in range(depth-2):
                layers.extend([nn.Linear(width, width), nn.ReLU()])
            layers.append(nn.Linear(width, dimension))
            self.net = nn.Sequential(*layers)

    def forward(self, z, t):
        t = torch.as_tensor(t, device=z.device, dtype=z.dtype)
        if t.numel() == 1:
            t = t.reshape(1, 1).expand(z.shape[0], 1)
        else:
            t = t.reshape(z.shape[0], 1)
        phase = t*self.frequencies[None, :]*2*math.pi
        return self.net(torch.cat((z, phase.sin(), phase.cos()), dim=-1))
