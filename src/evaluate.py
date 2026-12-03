"""Full-dimensional evaluation; projections are used only for display/2D metrics."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from .parameterization import to_velocity
from .sample import integrate


SPLIT_SEEDS = {"validation": 41000, "test": 51000}


def seeded_generator(seed: int, device: str | torch.device) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def sliced_wasserstein(a: Tensor, b: Tensor, directions: int = 128) -> float:
    """2D sliced W1, equal angular quadrature and empirical quantiles.

    Uses a deterministic midpoint direction grid; never consumes training RNG.
    """
    if len(a) == 0 or len(b) == 0:
        return math.nan
    angles = (torch.arange(directions, device=a.device, dtype=a.dtype) + 0.5) * math.pi / directions
    axes = torch.stack((angles.cos(), angles.sin()))
    pa, pb = (a @ axes).sort(dim=0).values, (b @ axes).sort(dim=0).values
    if len(a) != len(b):
        q = (torch.arange(max(len(a), len(b)), device=a.device, dtype=a.dtype) + 0.5) / max(len(a), len(b))
        pa = torch.quantile(pa, q, dim=0)
        pb = torch.quantile(pb, q, dim=0)
    return (pa - pb).abs().mean().item()


def nearest_curve(points: Tensor, curve: Tensor, chunk_size: int = 256) -> tuple[Tensor, Tensor]:
    """Distance to a discretized curve and nearest node, in original sample order."""
    distances, indices = [], []
    for block in points.split(chunk_size):
        d, idx = torch.cdist(block, curve).min(dim=1)
        distances.append(d)
        indices.append(idx)
    if not distances:
        return points.new_empty(0), torch.empty(0, device=points.device, dtype=torch.long)
    return torch.cat(distances), torch.cat(indices)


def distribution_metrics(samples: Tensor, reference: Tensor, P: Tensor, curve: Tensor,
                         *, view_limit: float = 4.0, divergence_radius: float = 100.0,
                         occupancy_bins: int = 20) -> dict[str, Any]:
    """Report failure fractions over all samples; quality metrics condition on finite rows.

    RMS_perp is sqrt(mean squared VECTOR distance), not per-coordinate RMS.
    D=2 perpendicular per-coordinate MSE is undefined (None).
    """
    finite = torch.isfinite(samples).all(dim=1)
    good = samples[finite]
    u = good @ P
    ref_finite = reference[torch.isfinite(reference).all(dim=1)]
    ref_u = ref_finite @ P
    result: dict[str, Any] = {
        "sample_count": len(samples), "finite_sample_count": len(good),
        "nonfinite_fraction": 1 - finite.float().mean().item(),
        "diverged_fraction": ((~finite).sum().item() + (good.norm(dim=1) > divergence_radius).sum().item()) / len(samples),
        "offscreen_fraction": ((~finite).sum().item() + (u.abs() > view_limit).any(dim=1).sum().item()) / len(samples),
    }
    if not len(good):
        result.update({k: None for k in ("sliced_wasserstein_2d", "off_subspace_rms", "perpendicular_mse_per_coordinate", "curve_distance_mean", "curve_distance_rms", "occupancy_total_variation")})
        result["occupancy_fractions"] = [None] * occupancy_bins
        return result
    residual = good - u @ P.T
    perp_sq = residual.square().sum(dim=1).mean().item() if P.shape[0] > 2 else 0.0
    d, idx = nearest_curve(u, curve)
    ref_d, ref_idx = nearest_curve(ref_u, curve)
    bins = torch.clamp(idx * occupancy_bins // len(curve), max=occupancy_bins - 1)
    ref_bins = torch.clamp(ref_idx * occupancy_bins // len(curve), max=occupancy_bins - 1)
    hist = torch.bincount(bins, minlength=occupancy_bins).float() / len(bins)
    ref_hist = torch.bincount(ref_bins, minlength=occupancy_bins).float() / len(ref_bins)
    result.update({
        "sliced_wasserstein_2d": sliced_wasserstein(u, ref_u),
        "off_subspace_rms": math.sqrt(perp_sq),
        "perpendicular_mse_per_coordinate": perp_sq / (P.shape[0] - 2) if P.shape[0] > 2 else None,
        "curve_distance_mean": d.mean().item(), "curve_distance_rms": d.square().mean().sqrt().item(),
        "reference_curve_distance_mean": ref_d.mean().item(),
        "occupancy_total_variation": (hist - ref_hist).abs().sum().item() / 2,
        "occupancy_fractions": hist.tolist(), "reference_occupancy_fractions": ref_hist.tolist(),
    })
    return result


@torch.inference_mode()
def binned_validation(config: dict, model: torch.nn.Module, spiral: Any, P: Tensor,
                      *, count_per_bin: int = 256, bins: int = 10) -> list[dict[str, Any]]:
    """Fixed held-out pairs with time uniform WITHIN each bin, not training-weighted loss."""
    device, dtype = P.device, P.dtype
    seed = SPLIT_SEEDS["validation"] + int(config["seed"])
    data_g, noise_g, time_g = [seeded_generator(seed + n, device) for n in (0, 1, 2)]
    delta = config["time"]["delta"]
    edges = torch.linspace(delta, 1 - delta, bins + 1, device=device, dtype=dtype)
    was_training = model.training
    model.eval()
    out = []
    try:
        for left, right in zip(edges[:-1], edges[1:]):
            x = spiral.sample(count_per_bin, data_g, device=device, dtype=dtype) @ P.T
            eps = torch.randn(x.shape, generator=noise_g, device=device, dtype=dtype)
            t = left + (right - left) * torch.rand((len(x), 1), generator=time_g, device=device, dtype=dtype)
            z = t * x + (1 - t) * eps
            error = to_velocity(model(z, t), z, t, config["target"]) - (x - eps)
            parallel = error @ P
            perp = error - parallel @ P.T
            finite = bool(torch.isfinite(error).all())
            out.append({"t_left": left.item(), "t_right": right.item(), "count": len(x),
                        "nonfinite_fraction": 1 - torch.isfinite(error).all(1).float().mean().item(),
                        "v_mse_per_coordinate": error.square().mean().item() if finite else None,
                        "v_squared_error_vector": error.square().sum(1).mean().item() if finite else None,
                        "parallel_mse_per_coordinate": parallel.square().mean().item() if finite else None,
                        "perpendicular_mse_per_coordinate": perp.square().sum(1).mean().item() / (P.shape[0] - 2) if finite and P.shape[0] > 2 else None})
    finally:
        model.train(was_training)
    return out


@torch.inference_mode()
def evaluate(config: dict, model: torch.nn.Module, spiral: Any, P: Tensor,
             *, sample_count: int = 10000, steps: int = 50, split: str = "test",
             batch_size: int = 512, web_samples: int = 1000,
             method: str = "heun", curve_nodes: int = 4096) -> tuple[dict, dict]:
    """Store only final D-dimensional states and small projected display trajectories."""
    if sample_count < 1 or batch_size < 1 or not 0 <= web_samples <= sample_count:
        raise ValueError("Require positive sample/batch counts and 0 <= web_samples <= sample_count")
    if split not in SPLIT_SEEDS:
        raise ValueError("split must be validation or test")
    device, dtype = P.device, P.dtype
    seed = SPLIT_SEEDS[split] + int(config["seed"])
    # Generate full initial tensor once, ensuring batching never changes paired initial conditions.
    z0 = torch.randn((sample_count, P.shape[0]), generator=seeded_generator(seed + 1, device), device=device, dtype=dtype)
    ref = spiral.sample(sample_count, seeded_generator(seed, device), device=device, dtype=dtype) @ P.T
    frames: list[list[Tensor]] = [[] for _ in range(steps + 1)]
    perp_sums = [0.0] * (steps + 1)
    perp_counts = [0] * (steps + 1)
    times = [0.0] * (steps + 1)
    finals = []
    was_training = model.training
    model.eval()
    delta = config["time"]["delta"]
    try:
        for start in range(0, sample_count, batch_size):
            initial = z0[start:start + batch_size]
            def callback(step: int, t: float, state: Tensor) -> None:
                times[step] = float(t)
                projected = state @ P
                finite = torch.isfinite(state).all(1)
                residual = state[finite] - projected[finite] @ P.T
                perp_sums[step] += residual.square().sum().item() if P.shape[0] > 2 else 0.0
                perp_counts[step] += int(finite.sum())
                n = max(0, min(len(state), web_samples - start))
                if n:
                    shown = projected[:n].clone()
                    shown[~finite[:n]] = math.nan
                    frames[step].append(shown.cpu())
            def field(z: Tensor, t: Tensor) -> Tensor:
                return to_velocity(model(z, t), z, t, config["target"])
            finals.append(integrate(field, initial, steps=steps, delta=delta, method=method, callback=callback))
    finally:
        model.train(was_training)
    samples = torch.cat(finals)
    metadata = spiral.metadata()
    theta_min = metadata.get("theta_min", 0.0)
    theta_max = metadata.get("theta_max", 4 * math.pi)
    if "config" in metadata:
        theta_min = metadata["config"].get("theta_min", theta_min)
        theta_max = metadata["config"].get("theta_max", theta_max)
    theta = torch.linspace(theta_min, theta_max, curve_nodes, device=device, dtype=dtype)
    curve = spiral.curve(theta)
    metrics = distribution_metrics(samples, ref, P, curve)
    # Same-time reference makes residual finite-time noise explicit, separately from clean data.
    end = 1 - delta
    finite_ref = end * ref + delta * torch.randn(ref.shape, generator=seeded_generator(seed + 2, device), device=device, dtype=dtype)
    finite_metrics = distribution_metrics(finite_ref, ref, P, curve)
    metrics["finite_time_reference_off_subspace_rms"] = finite_metrics["off_subspace_rms"]
    metrics["finite_time_expected_off_subspace_rms"] = delta * math.sqrt(max(P.shape[0] - 2, 0))
    metrics["finite_time_reference_sliced_wasserstein_2d"] = finite_metrics["sliced_wasserstein_2d"]
    web = {"schema_version": 1, "run_id": config.get("run_id", f'{config.get("phase", config.get("kind", "unspecified"))}-D{config["dimension"]}-w{config["width"]}-{config["target"]}-s{config["seed"]}'),
           "D": config["dimension"], "width": config["width"], "target": config["target"], "seed": config["seed"],
           "times": times, "frames": [torch.cat(parts).tolist() if parts else [] for parts in frames],
           "off_subspace_rms": [math.sqrt(s / n) if n else None for s, n in zip(perp_sums, perp_counts)],
           "reference": (ref[:web_samples] @ P).cpu().tolist(),
           "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float)) or v is None},
           "metadata": {"delta": delta, "steps": steps, "nfe": steps * (2 if method == "heun" else 1), "solver": method,
                        "split": split, "sample_count": sample_count, "display_sample_count": web_samples,
                        "kind": config.get("kind", config.get("phase", "unspecified")), "axis_limit": 4,
                        "curve_nodes": curve_nodes, "sliced_wasserstein_directions": 128,
                        "occupancy_bins": 20, "divergence_radius": 100.0,
                        "curve_metric": "Nearest node of an equally spaced theta grid; finite-resolution approximation.",
                        "frame_finite_sample_count": perp_counts,
                        "frame_nonfinite_fraction": [1 - n / sample_count for n in perp_counts],
                        "failure_metric_policy": "Quality metrics condition on finite rows; failure fractions use all rows.",
                        "endpoint_policy": "Gaussian approximation at delta; raw ODE state at 1-delta. No final projection/correction."}}
    return metrics, web
