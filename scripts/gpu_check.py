"""Run a small actual CUDA/PyG forward/backward check inside Slurm."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform


def check() -> dict:
    import torch
    from torch_geometric.nn import GINConv

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the selected Python environment")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible allocated GPU")
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    conv = GINConv(torch.nn.Sequential(
        torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 8),
    )).to(device)
    x = torch.randn(4, 8, device=device, requires_grad=True)
    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], device=device)
    loss = conv(x, edges).square().mean()
    loss.backward()
    torch.cuda.synchronize()
    if x.grad is None or not torch.isfinite(x.grad).all().item():
        raise RuntimeError("Non-finite or missing GPU gradients")
    properties = torch.cuda.get_device_properties(0)
    return {
        "status": "passed", "python": platform.python_version(),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "torch_geometric": importlib.metadata.version("torch-geometric"),
        "gpu": properties.name,
        "vram_gib": round(properties.total_memory / 2**30, 2),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "check": "small GIN forward/backward, FP32; not a training benchmark",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = check()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
