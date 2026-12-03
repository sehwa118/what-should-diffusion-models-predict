"""Create a deterministic data-only diagnostic; performs no model training."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.data import Spiral, embedding
from src.train import read_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--out", default="artifacts/verification")
    args = parser.parse_args()
    config = read_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spiral = Spiral(config["spiral"])
    u = spiral.sample(10000, torch.Generator().manual_seed(81000), dtype=torch.float64)
    theta = torch.linspace(spiral.config.theta_min, spiral.config.theta_max, 4000, dtype=torch.float64)
    curve = spiral.curve(theta)
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    ax.scatter(u[:, 0], u[:, 1], s=1, alpha=.25, label="Uniform angle + intrinsic thickness")
    ax.plot(curve[:, 0], curve[:, 1], color="black", lw=.7, label="Normalized center curve")
    ax.set(xlabel="Intrinsic coordinate 1", ylabel="Intrinsic coordinate 2",
           title="Project choice: thin two-turn spiral", aspect="equal", xlim=(-3, 3), ylim=(-3, 3))
    ax.legend(loc="upper right", fontsize=7)
    fig.savefig(out/"spiral-preview.png", dpi=160)
    plt.close(fig)
    diagnostics = {
        "kind": "data-only verification; no learned model",
        "data": spiral.metadata(),
        "sample_seed": 81000,
        "sample_count": len(u),
        "empirical_mean": u.mean(0).tolist(),
        "empirical_vector_second_moment": float(u.square().sum(1).mean()),
        "population_vector_second_moment": 2.0,
        "snr_definition": "t^2 E||x||^2 / ((1-t)^2 * noise_dimension)",
        "dimensions": [],
    }
    for dimension in (2, 8, 16, 512):
        p = embedding(dimension, config["projection_seed"], dtype=torch.float64)
        x = u@p.T
        residual = x-(x@p)@p.T
        diagnostics["dimensions"].append({
            "dimension": dimension,
            "orthogonality_max_error": float((p.T@p-torch.eye(2)).abs().max()),
            "data_perpendicular_rms": float(residual.square().sum(1).mean().sqrt()),
            "snr": [{"t": t, "full_D": 2*t*t/((1-t)**2*dimension),
                     "intrinsic_subspace": t*t/(1-t)**2} for t in (.01, .1, .5, .9, .99)],
        })
    (out/"spiral-diagnostics.json").write_text(json.dumps(diagnostics, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"preview": str(out/"spiral-preview.png"), "diagnostics": str(out/"spiral-diagnostics.json")}))


if __name__ == "__main__":
    main()
