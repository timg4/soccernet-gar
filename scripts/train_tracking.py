"""Train only, on a pinned checkout and a prepared development config."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess

from gpu_check import check
from prepare_tracking_run import sha256

OSL_REVISION = "b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68"


def validate_smoke(run_dir: Path) -> dict:
    import torch
    run_dir = run_dir.resolve()
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    if result.get("phase") != "smoke":
        raise RuntimeError("Preflight result is not a smoke run")
    checkpoint = Path(result.get("checkpoint", "")).resolve()
    if not checkpoint.is_relative_to(run_dir) or not checkpoint.is_file():
        raise RuntimeError("Smoke checkpoint missing or outside its run directory")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    metric = state.get("best_metric")
    if state.get("monitor") != "loss" or metric is None or not math.isfinite(float(metric)):
        raise RuntimeError("Smoke checkpoint has no finite validation loss")
    weights = state.get("state_dict", {})
    if not weights or not all(torch.isfinite(value).all().item() for value in weights.values()):
        raise RuntimeError("Smoke checkpoint contains missing/non-finite weights")
    return {"run_dir": str(run_dir), "checkpoint": str(checkpoint),
            "validation_loss": float(metric), "checkpoint_sha256": sha256(checkpoint)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--osl-root", type=Path, required=True)
    parser.add_argument("--require-smoke-run", type=Path)
    args = parser.parse_args()
    run_dir, osl_root = args.run_dir.resolve(), args.osl_root.resolve()
    smoke_report = validate_smoke(args.require_smoke_run) if args.require_smoke_run else None
    audit = json.loads((run_dir / "manifest-audit.json").read_text(encoding="utf-8"))
    if sha256(run_dir / "config.yaml") != audit["config_sha256"]:
        raise RuntimeError("Prepared config was changed after audit")
    for split in ("train", "valid"):
        if sha256(Path(audit[split]["path"])) != audit[split]["sha256"]:
            raise RuntimeError(f"{split} manifest changed after audit")
    revision = subprocess.check_output(
        ["git", "-C", str(osl_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != OSL_REVISION:
        raise RuntimeError("Unexpected OpenSportsLib revision")
    dirty = subprocess.check_output(
        ["git", "-C", str(osl_root), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    ).strip()
    if dirty:
        raise RuntimeError("OpenSportsLib reference checkout has tracked changes")
    import opensportslib
    from opensportslib.apis import ClassificationModel

    if not Path(opensportslib.__file__).resolve().is_relative_to(osl_root):
        raise RuntimeError("Installed OpenSportsLib is not from GAR_OSL_ROOT")
    report = check()
    report.update({"osl_revision": revision, "phase": audit["phase"],
                   "seed": audit["seed"], "evaluation": "validation only",
                   "smoke_preflight": smoke_report})
    (run_dir / "runtime.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    model = ClassificationModel(config=str(run_dir / "config.yaml"))
    checkpoint = model.train(use_ddp=False, use_wandb=False)
    (run_dir / "result.json").write_text(
        json.dumps({"checkpoint": str(checkpoint), "phase": audit["phase"],
                    "test_inference_performed": False}, indent=2), encoding="utf-8"
    )
    print(f"Training completed. Checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
