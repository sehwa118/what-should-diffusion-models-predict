import math

import pytest
import torch

from src.data import RNGStreams, Spiral, embedding, sample_times
from src.models import PredictionMLP
from src.parameterization import from_velocity, interpolate, to_velocity
from src.sample import integrate


@pytest.mark.parametrize("target", ["x", "epsilon", "v"])
def test_conversions_and_weighted_loss(target):
    g = torch.Generator().manual_seed(21)
    x = torch.randn(23, 8, generator=g, dtype=torch.float64)
    noise = torch.randn(23, 8, generator=g, dtype=torch.float64)
    t = torch.linspace(.001, .999, 23, dtype=torch.float64)[:, None]
    z, v = interpolate(x, noise, t), x-noise
    direct = {"x": x, "epsilon": noise, "v": v}[target]
    torch.testing.assert_close(to_velocity(direct, z, t, target), v)
    torch.testing.assert_close(from_velocity(v, z, t, target), direct)
    prediction = direct+.1*torch.randn(direct.shape, generator=g, dtype=torch.float64)
    err = to_velocity(prediction, z, t, target)-v
    weight = {"x": (1-t).pow(-2), "epsilon": t.pow(-2), "v": torch.ones_like(t)}[target]
    torch.testing.assert_close(err.square().mean(), (weight*(prediction-direct).square()).mean())


@pytest.mark.parametrize("dimension", [2, 8, 16, 512])
def test_embedding_geometry_and_perpendicular_velocity_identity(dimension):
    p = embedding(dimension, dtype=torch.float64)
    torch.testing.assert_close(p.T@p, torch.eye(2, dtype=torch.float64))
    u = Spiral().sample(30, torch.Generator().manual_seed(8), dtype=torch.float64)
    x = u@p.T
    noise = torch.randn_like(x)
    t = .33
    z = interpolate(x, noise, t)
    v = x-noise
    q = lambda a: a-(a@p)@p.T
    torch.testing.assert_close(x@p, u)
    torch.testing.assert_close(x.square().sum(1), u.square().sum(1))
    torch.testing.assert_close(q(v), -q(z)/(1-t))
    torch.testing.assert_close(q(x), torch.zeros_like(x), atol=1e-12, rtol=0)
    torch.testing.assert_close(x, (x@p)@p.T+q(x))


def test_spiral_fixed_population_normalization_and_thickness():
    spiral = Spiral()
    c = spiral.config
    # Dense deterministic quadrature checks the independent analytic constants.
    n = 100000
    theta = c.theta_min+(torch.arange(n, dtype=torch.float64)+.5)*(c.theta_max-c.theta_min)/n
    curve = spiral.curve(theta)
    torch.testing.assert_close(curve.mean(0), torch.zeros(2, dtype=torch.float64), atol=1e-8, rtol=0)
    torch.testing.assert_close(curve.square().sum(1).mean()+2*(c.sigma_data/spiral.scale)**2,
                               torch.tensor(2., dtype=torch.float64), atol=1e-8, rtol=0)
    # Noise is introduced only in intrinsic coordinates, independent of D.
    u = spiral.sample(50, torch.Generator().manual_seed(6))
    assert u.shape == (50, 2)


@pytest.mark.parametrize("method,nfe", [("euler", 1), ("heun", 2)])
def test_constant_solver_endpoints_callbacks_and_nfe(method, nfe):
    initial = torch.tensor([[2., -1.]], dtype=torch.float64)
    calls, frames = [], []
    def field(z, t):
        calls.append(float(t))
        return torch.full_like(z, 3)
    result = integrate(field, initial, steps=17, delta=.01, method=method,
                       callback=lambda i,t,z: frames.append((i,t,z.clone())))
    torch.testing.assert_close(result, initial+3*.98)
    torch.testing.assert_close(initial, torch.tensor([[2., -1.]], dtype=torch.float64))
    assert len(calls) == 17*nfe
    assert len(frames) == 18
    assert frames[0][1] == pytest.approx(.01)
    assert frames[-1][1] == pytest.approx(.99)
    assert all(.01 <= t <= .99 for t in calls)


@pytest.mark.parametrize("delta", [.01, .001, .0001])
def test_heun_second_order_convergence_and_delta(delta):
    initial = torch.ones(1, 1, dtype=torch.float64)
    exact = math.exp(1-2*delta)
    errors = [abs(integrate(lambda z,t: z, initial, steps=s, delta=delta).item()-exact)
              for s in [50, 100, 200]]
    assert errors[0]/errors[1] > 3.8
    assert errors[1]/errors[2] > 3.8


def test_rng_streams_resume_and_evaluation_isolation():
    a, b = RNGStreams(42), RNGStreams(42)
    torch.testing.assert_close(torch.randn(8, generator=a["noise"]), torch.randn(8, generator=b["noise"]))
    torch.randn(300, generator=a["validation"])
    torch.randn(100, generator=a["sampling"])
    torch.testing.assert_close(Spiral().sample(8, a["data"]), Spiral().sample(8, b["data"]))
    state = a.state_dict()
    expected = sample_times(50, a["time"])
    a.load_state_dict(state)
    torch.testing.assert_close(expected, sample_times(50, a["time"]), rtol=0, atol=0)


def test_time_law_is_conditional_not_clamped():
    t = sample_times(10000, torch.Generator().manual_seed(1), delta=.2)
    assert bool(((t >= .2) & (t <= .8)).all())
    assert not bool(((t == .2) | (t == .8)).any())
    # Compare conditional-logit-normal CDF against its analytic CDF.
    normal = torch.distributions.Normal(-.8, .8)
    cdf = lambda s: normal.cdf(torch.logit(torch.tensor(s))).item()
    expected = (cdf(.4)-cdf(.2))/(cdf(.8)-cdf(.2))
    assert abs((t <= .4).float().mean().item()-expected) < .02


def test_model_depth_shape_initialization_and_global_rng_isolation():
    torch.manual_seed(6)
    state = torch.get_rng_state()
    a = PredictionMLP(8, width=16, seed=8)
    assert torch.equal(state, torch.get_rng_state())
    b = PredictionMLP(8, width=16, seed=8)
    assert len([m for m in a.modules() if isinstance(m, torch.nn.Linear)]) == 5
    for x,y in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(x,y,rtol=0,atol=0)
    z = torch.randn(4,8)
    assert a(z,.3).shape == z.shape
    assert not torch.equal(a(z,.3), a(z,.7))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("target", ["x", "epsilon", "v"])
def test_cpu_gpu_small_example_loss_and_gradients(target):
    cpu = PredictionMLP(8,width=16,seed=4)
    gpu = PredictionMLP(8,width=16,seed=4).cuda()
    g = torch.Generator().manual_seed(17)
    x,noise = torch.randn(9,8,generator=g), torch.randn(9,8,generator=g)
    t = torch.linspace(.05,.95,9)[:,None]
    z = interpolate(x,noise,t)
    lcpu = (to_velocity(cpu(z,t),z,t,target)-(x-noise)).square().mean()
    lgpu = (to_velocity(gpu(z.cuda(),t.cuda()),z.cuda(),t.cuda(),target)-(x-noise).cuda()).square().mean()
    lcpu.backward()
    lgpu.backward()
    torch.testing.assert_close(lcpu,lgpu.cpu(),rtol=1e-4,atol=1e-5)
    for a,b in zip(cpu.parameters(),gpu.parameters()):
        assert bool(torch.isfinite(b.grad).all())
        torch.testing.assert_close(a.grad,b.grad.cpu(),rtol=2e-3,atol=2e-5)
