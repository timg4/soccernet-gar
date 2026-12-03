"""Audit train/valid manifests and create an isolated reference run config.

Manifest structure, IDs, labels and match separation are checked here.
Tracking values and frame timing still need the planned data audit.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import yaml

CLASSES = {
    "PASS", "PLAYER SUCCESSFUL TACKLE", "OUT", "HEADER", "THROW IN",
    "CROSS", "FREE KICK", "SHOT", "GOAL", "HIGH PASS",
}
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path) -> tuple[set[str], dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw.get("data")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Empty or invalid OSL data array: {path}")
    ids: set[str] = set()
    games: set[str] = set()
    counts: Counter = Counter()
    for row in rows:
        sample_id = row.get("id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"Missing/non-string sample ID in {path}")
        if sample_id in ids:
            raise ValueError(f"Duplicate ID in {path}: {sample_id}")
        ids.add(sample_id)
        game_id = row.get("metadata", {}).get("game_id")
        if game_id is None or not str(game_id).strip():
            raise ValueError(f"Missing game_id in {path}: {sample_id}")
        games.add(str(game_id))
        label = row.get("labels", {}).get("action", {}).get("label")
        if label not in CLASSES:
            raise ValueError(f"Unexpected label in {path}: {label!r}")
        counts[label] += 1
    missing = CLASSES - counts.keys()
    if missing:
        raise ValueError(f"Classes missing from {path}: {sorted(missing)}")
    return ids, {
        "path": str(path), "sha256": sha256(path), "count": len(rows),
        "class_counts": dict(sorted(counts.items())),
        "game_count": len(games), "game_ids": sorted(games),
    }


def prepare(data_root: Path, run_dir: Path, seed: int, phase: str,
            selection_monitor: str = "loss") -> dict:
    if seed < 0 or phase not in {"smoke", "baseline"}:
        raise ValueError("Invalid seed or phase")
    if selection_monitor not in {"loss", "balanced_accuracy"}:
        raise ValueError("Unsupported selection monitor")
    if phase == "smoke" and selection_monitor != "loss":
        raise ValueError("Smoke gate requires reference loss selection")
    data_root, run_dir = data_root.resolve(), run_dir.resolve()
    if any(run_dir.glob("*")):
        raise ValueError(f"Run directory must be empty: {run_dir}")
    train_path = data_root / "train" / "train.json"
    valid_path = data_root / "valid" / "valid.json"
    train_ids, train_report = read_manifest(train_path)
    valid_ids, valid_report = read_manifest(valid_path)
    overlap = train_ids & valid_ids
    if overlap:
        raise ValueError(f"Train/valid IDs overlap ({len(overlap)} IDs)")
    game_overlap = set(train_report["game_ids"]) & set(valid_report["game_ids"])
    if game_overlap:
        raise ValueError(f"Train/valid games overlap: {sorted(game_overlap)}")

    base = PROJECT_ROOT / "configs" / "upstream_tracking.yaml"
    config = yaml.safe_load(base.read_text(encoding="utf-8"))
    paths = config["SYSTEM"]["paths"]
    for key, directory in (("log_dir", "logs"), ("save_dir", "checkpoints"),
                           ("work_dir", "work")):
        paths[key] = str(run_dir / directory)
    config["SYSTEM"]["gpu"]["count"] = 1
    config["SYSTEM"]["reproducibility"]["seed"] = seed
    common = config["DATA"]["common"]
    common["data_root"] = str(data_root)
    for split, path in (("train", train_path), ("valid", valid_path)):
        common["splits"][split]["source_path"] = str(path.parent)
        common["splits"][split]["annotation_path"] = str(path)
    # OSL expects a test slot in several code paths. In DEVELOPMENT ONLY,
    # deliberately alias it to valid. No actual test path is configured.
    common["splits"]["test"] = deepcopy(common["splits"]["valid"])
    if selection_monitor == "balanced_accuracy":
        config["TRAIN"]["selection"]["monitor"] = "balanced_accuracy"
        config["TRAIN"]["selection"]["mode"] = "max"
    if phase == "smoke":
        config["TRAIN"]["epochs"] = 1
        config["TRAIN"]["sampling"]["samples_per_class"] = 32
        config["TRAIN"]["checkpoint"]["save_every"] = 1
    report = {
        "phase": phase, "seed": seed, "selection_monitor": selection_monitor,
        "experiment": "E00" if selection_monitor == "loss" else "E01",
        "train": train_report, "valid": valid_report,
        "reference_config_sha256": sha256(base),
        "evaluation_alias": "test slot points to valid; development only",
        "checks_not_yet_performed": ["tracking contents", "frame timing"],
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    report["config_sha256"] = sha256(config_path)
    (run_dir / "manifest-audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--phase", choices=["smoke", "baseline"], required=True)
    parser.add_argument("--selection-monitor", choices=["loss", "balanced_accuracy"], default="loss")
    args = parser.parse_args()
    report = prepare(args.data_root, args.run_dir, args.seed, args.phase, args.selection_monitor)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
