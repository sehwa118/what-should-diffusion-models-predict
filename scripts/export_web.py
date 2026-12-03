"""Evaluate a checkpoint and export projected ODE frames without storing full-D paths.

Usage: .venv/bin/python -m scripts.export_web artifacts/run/last.pt --output artifacts/web
Default destination is deliberately not the published web/public/data directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import torch

from src.evaluate import binned_validation, evaluate
from src.train import load_run


def json_safe(value: Any) -> Any:
    """Strict JSON uses null for non-finite coordinates/statistics, never NaN literals."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_safe(value), allow_nan=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def checkpoint_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_checkpoint(checkpoint: Path, output: Path, *, device: str = "cpu", samples: int = 10000,
                      web_samples: int = 1000, steps: int = 50, split: str = "test",
                      batch_size: int = 512, method: str = "heun") -> dict:
    config, model, spiral, P = load_run(checkpoint, device)
    # User-owned local checkpoint; it contains optimizer/RNG objects as well as tensors.
    provenance = torch.load(checkpoint, map_location="cpu", weights_only=False)
    source_environment = provenance.get("environment", {})
    checkpoint_step = provenance.get("step")
    del provenance
    metrics, payload = evaluate(config, model, spiral, P, sample_count=samples,
                                steps=steps, split=split, batch_size=batch_size,
                                web_samples=web_samples, method=method)
    run_id = payload["run_id"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id):
        raise ValueError("run_id must be a safe filename")
    payload["metadata"].update({"checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash(checkpoint),
                                "config": config, "data": spiral.metadata(),
                                "checkpoint_step": checkpoint_step, "environment": source_environment,
                                "projection_sha256": hashlib.sha256(P.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
                                "initial_conditions_seed": 51001 + config["seed"] if split == "test" else 41001 + config["seed"],
                                "frame_policy": "Exact stored solver times; fixed sample order; no display interpolation."})
    validation = binned_validation(config, model, spiral, P)
    write_json(output / f"{run_id}.json", payload)
    write_json(output / f"{run_id}.evaluation.json", {"metrics": metrics, "validation_time_bins": validation,
                                                      "metadata": payload["metadata"]})
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"schema_version": 1, "runs": []}
    descriptor = {key: payload[key] for key in ("run_id", "D", "width", "target", "seed")}
    descriptor["url"] = f"{run_id}.json"
    manifest["runs"] = [run for run in manifest["runs"] if run["run_id"] != run_id] + [descriptor]
    write_json(manifest_path, manifest)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/web"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--web-samples", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--method", choices=("euler", "heun"), default="heun")
    args = parser.parse_args()
    payload = export_checkpoint(args.checkpoint, args.output, device=args.device, samples=args.samples,
                                web_samples=args.web_samples, steps=args.steps, split=args.split,
                                batch_size=args.batch_size, method=args.method)
    print(json.dumps({"run_id": payload["run_id"], "output": str(args.output), "metrics": json_safe(payload["metrics"])}))


if __name__ == "__main__":
    main()
