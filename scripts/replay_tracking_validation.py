"""Reload a completed checkpoint and replay only its audited validation split."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import subprocess

import yaml

from analyze_tracking_run import evaluate, index_rows
from prepare_tracking_run import CLASSES, sha256
from train_tracking import OSL_REVISION


def prepare_replay(run_dir: Path, output_dir: Path) -> tuple[dict, Path, Path, Path]:
    run_dir = run_dir.resolve()
    audit = json.loads((run_dir / "manifest-audit.json").read_text())
    original = run_dir / "config.yaml"
    if sha256(original) != audit["config_sha256"]:
        raise ValueError("Training config changed after its audit")
    config = yaml.safe_load(original.read_text())
    splits = config["DATA"]["common"]["splits"]
    valid = Path(splits["valid"]["annotation_path"]).resolve()
    if valid != Path(audit["valid"]["path"]).resolve():
        raise ValueError("Validation path does not match its audit")
    if sha256(valid) != audit["valid"]["sha256"]:
        raise ValueError("Validation manifest changed")
    if Path(splits["test"]["annotation_path"]).resolve() != valid:
        raise ValueError("Development test slot must already point to validation")
    result = json.loads((run_dir / "result.json").read_text())
    checkpoint = Path(result["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(run_dir) or not checkpoint.is_file():
        raise ValueError("Checkpoint missing or outside its run directory")
    saved_config = yaml.safe_load((checkpoint.parent / "config.yaml").read_text())
    classes = saved_config["DATA"]["common"]["classes"]
    if len(classes) != len(CLASSES) or set(classes) != CLASSES:
        raise ValueError("Checkpoint has invalid class metadata")
    config["DATA"]["common"]["classes"] = classes
    config["DATA"]["common"]["num_classes"] = len(classes)
    splits["test"] = deepcopy(splits["valid"])
    for key, directory in (("log_dir", "logs"), ("save_dir", "framework"), ("work_dir", "work")):
        config["SYSTEM"]["paths"][key] = str(output_dir / directory)
    epoch = int(re.search(r"best_epoch_(\d+)\.pt$", checkpoint.name)[1])
    historical = checkpoint.parent.parent / str(epoch) / f"predictions_valid_epoch_{epoch}.json"
    return config, checkpoint, valid, historical


def compare_predictions(annotations: dict, historical: dict, replayed: dict) -> dict:
    metrics = evaluate(annotations, replayed)
    previous_metrics = evaluate(annotations, historical)
    previous, current = index_rows(historical), index_rows(replayed)
    changed = []
    confidence_delta = []
    for sample_id, row in previous.items():
        old = row["labels"]["action"]
        new = current[sample_id]["labels"]["action"]
        if old["label"] != new["label"]:
            changed.append(sample_id)
        old_conf, new_conf = float(old["confidence"]), float(new["confidence"])
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in (old_conf, new_conf)):
            raise ValueError("Non-finite or invalid confidence")
        confidence_delta.append(abs(old_conf-new_conf))
    return {
        "metrics": metrics, "historical_metrics": previous_metrics,
        "label_mismatches": len(changed), "changed_ids": changed,
        "max_confidence_difference": max(confidence_delta),
        "labels_match_historical_epoch": not changed,
        "balanced_accuracy_difference": metrics["balanced_accuracy"]-previous_metrics["balanced_accuracy"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--osl-root", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    output = run / "validation-replay"
    config, checkpoint, valid, historical = prepare_replay(run, output)
    revision = subprocess.check_output(["git", "-C", str(args.osl_root), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(args.osl_root), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if revision != OSL_REVISION or dirty:
        raise RuntimeError("Replay requires the clean pinned OpenSportsLib checkout")
    import opensportslib
    import torch
    from opensportslib.apis import ClassificationModel
    if not Path(opensportslib.__file__).resolve().is_relative_to(args.osl_root.resolve()):
        raise RuntimeError("Unexpected installed OpenSportsLib checkout")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Replay requires exactly one allocated CUDA GPU")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not state.get("state_dict") or not all(torch.isfinite(x).all().item() for x in state["state_dict"].values()):
        raise RuntimeError("Checkpoint has missing/non-finite weights")
    output.mkdir(exist_ok=False)
    config_path = output / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    model = ClassificationModel(config=str(config_path))
    # The API calls this argument test_set, but BOTH the explicit manifest and
    # its configured media source point to audited validation, never real test.
    predictions = model.infer(test_set=str(valid), weights=str(checkpoint),
                              use_ddp=False, use_wandb=False)
    prediction_path = output / "predictions_valid.json"
    prediction_path.write_text(json.dumps(predictions, indent=2))
    report = compare_predictions(json.loads(valid.read_text()),
                                 json.loads(historical.read_text()), predictions)
    audit = json.loads((run / "manifest-audit.json").read_text())
    report.update({
        "experiment": audit.get("experiment", "E00"), "seed": audit["seed"],
        "evaluation": "validation only", "real_test_inference_performed": False,
        "run_dir": str(run), "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint), "checkpoint_epoch": state["epoch"],
        "checkpoint_monitor": state["monitor"], "checkpoint_best_metric": float(state["best_metric"]),
        "validation_manifest_sha256": sha256(valid),
        "predictions_sha256": sha256(prediction_path),
        "replay_script_sha256": sha256(Path(__file__)), "osl_revision": revision,
    })
    (output / "replay-check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("run_dir", "label_mismatches", "max_confidence_difference")}))
    print("Replay balanced accuracy:", report["metrics"]["balanced_accuracy"])
    if not report["labels_match_historical_epoch"]:
        raise RuntimeError("Replay differs from historical predictions; inspect replay-check.json")


if __name__ == "__main__":
    main()
