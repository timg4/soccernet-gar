"""Evaluate saved validation predictions by sample ID; never run test inference."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import re

from prepare_tracking_run import CLASSES, sha256


def index_rows(document: dict) -> dict[str, dict]:
    rows = document.get("data")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Missing/nonempty data array required")
    indexed = {}
    for row in rows:
        sample_id = row.get("id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in indexed:
            raise ValueError("Missing or duplicate prediction/annotation ID")
        label = row.get("labels", {}).get("action", {}).get("label")
        if label not in CLASSES:
            raise ValueError(f"Unknown class: {label!r}")
        indexed[sample_id] = row
    return indexed


def evaluate(annotations: dict, predictions: dict) -> dict:
    truth, predicted = index_rows(annotations), index_rows(predictions)
    if truth.keys() != predicted.keys():
        raise ValueError("Prediction IDs must match the complete validation set exactly")
    labels = sorted(CLASSES)
    confusion = {label: Counter() for label in labels}
    games = defaultdict(lambda: {"samples": 0, "correct": 0})
    for sample_id, row in truth.items():
        actual = row["labels"]["action"]["label"]
        guess = predicted[sample_id]["labels"]["action"]["label"]
        confusion[actual][guess] += 1
        game_id = str(row.get("metadata", {}).get("game_id", "unknown"))
        games[game_id]["samples"] += 1
        games[game_id]["correct"] += int(actual == guess)
    per_class = []
    for label in labels:
        support = sum(confusion[label].values())
        if not support:
            raise ValueError(f"Validation class has no support: {label}")
        correct = confusion[label][label]
        predicted_count = sum(confusion[other][label] for other in labels)
        per_class.append({
            "label": label, "support": support, "correct": correct,
            "predicted": predicted_count, "recall": correct / support,
            "precision": correct / predicted_count if predicted_count else 0.0,
            "f1": 2 * correct / (support + predicted_count),
        })
    errors = sorted(
        ({"actual": actual, "predicted": guess, "count": count,
          "fraction_of_actual": count / sum(confusion[actual].values())}
         for actual in labels for guess, count in confusion[actual].items()
         if actual != guess), key=lambda row: row["count"], reverse=True,
    )
    return {
        "samples": len(truth), "classes": labels,
        "balanced_accuracy": sum(row["recall"] for row in per_class) / len(labels),
        "macro_f1": sum(row["f1"] for row in per_class) / len(labels),
        "accuracy": sum(row["correct"] for row in per_class) / len(truth),
        "per_class": per_class,
        "confusion_matrix": [[confusion[a][b] for b in labels] for a in labels],
        "largest_confusions_by_count": errors,
        "per_game_counts": dict(sorted(games.items())),
    }


def parse_log(text: str) -> list[dict]:
    rows = {}
    epoch = None
    for line in text.replace("\r", "\n").splitlines():
        match = re.fullmatch(r"Epoch (\d+)/(\d+)", line)
        if match:
            epoch = int(match[1])
            rows[epoch] = {"epoch": epoch}
        match = re.search(r"(Train|Val) Loss: ([\d.]+) \| (?:Train|Val) Bal Acc: ([\d.]+)", line)
        if match and epoch is not None:
            prefix = "train" if match[1] == "Train" else "valid"
            rows[epoch].update({f"{prefix}_loss": float(match[2]),
                                f"{prefix}_balanced_accuracy": float(match[3])})
            stamp = re.search(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}", line)
            if stamp:
                rows[epoch][f"{prefix}_timestamp"] = stamp[0]
    # The upstream trainer exits before logging scalar metrics on its final
    # early-stop epoch. Keep that missing row explicit, never fabricate it.
    return list(rows.values())


def plot_report(report: dict, output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    history = [row for row in report["history_rounded_from_log"] if "valid_loss" in row]
    selected = report["selected_checkpoint_epoch"]
    best_ba = report["best_logged_balanced_accuracy_epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    for prefix, label in (("train", "Train (class-balanced sampling)"), ("valid", "Validation")):
        axes[0].plot([r["epoch"] for r in history], [r[f"{prefix}_loss"] for r in history], label=label)
        axes[1].plot([r["epoch"] for r in history], [100*r[f"{prefix}_balanced_accuracy"] for r in history], label=label)
    for axis in axes:
        axis.axvline(selected, color="#9c1d42", linestyle="--",
                     label=f"Selection ({report['selection_monitor']}): epoch {selected}")
        if best_ba != selected:
            axis.axvline(best_ba, color="#087f8c", linestyle=":", label=f"Highest logged BA: epoch {best_ba}")
        axis.set_xlabel("Epoch")
        axis.grid(alpha=.2)
    axes[0].set_ylabel("Cross entropy")
    axes[1].set_ylabel("Balanced accuracy (%)")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"{report['experiment']} / seed {report['seed']} — validation only")
    fig.savefig(output_dir / "learning-curves.png", dpi=160)
    plt.close(fig)

    metrics = report["prediction_metrics"][str(selected)]
    matrix = np.array(metrics["confusion_matrix"])
    normalized = 100 * matrix / matrix.sum(axis=1, keepdims=True)
    labels = [name.replace("PLAYER SUCCESSFUL TACKLE", "TACKLE") for name in metrics["classes"]]
    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    chart = ax.imshow(normalized, vmin=0, vmax=100, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=50, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{normalized[i,j]:.0f}", ha="center", va="center",
                    fontsize=8, color="white" if normalized[i,j] > 55 else "black")
    fig.colorbar(chart, ax=ax, label="Share within true class (%)")
    ax.set_title(f"{report['experiment']} / seed {report['seed']} / epoch {selected} — validation")
    fig.savefig(output_dir / "confusion-matrix.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.artifacts_dir, args.output_dir
    audit = json.loads((source / "manifest-audit.json").read_text())
    annotations_path = source / "valid.json"
    if sha256(annotations_path) != audit["valid"]["sha256"]:
        raise ValueError("Validation annotations do not match the audited run")
    result = json.loads((source / "result.json").read_text())
    selected_epoch = int(re.search(r"best_epoch_(\d+)\.pt$", result["checkpoint"])[1])
    history = parse_log(next(source.glob("*.err")).read_text(encoding="utf-8"))
    best_ba_epoch = max((r for r in history if "valid_balanced_accuracy" in r),
                        key=lambda r: r["valid_balanced_accuracy"])["epoch"]
    annotations = json.loads(annotations_path.read_text())
    metrics, hashes = {}, {}
    for epoch in sorted({selected_epoch, best_ba_epoch}):
        path = source / f"predictions_valid_epoch_{epoch}.json"
        metrics[str(epoch)] = evaluate(annotations, json.loads(path.read_text()))
        hashes[str(epoch)] = sha256(path)
    report = {
        "evaluation": "validation only", "test_inference_performed": False,
        "seed": audit["seed"], "experiment": audit.get("experiment", "E00"),
        "selection_monitor": audit.get("selection_monitor", "loss"),
        "selected_checkpoint": result["checkpoint"],
        "selected_checkpoint_epoch": selected_epoch,
        "best_logged_balanced_accuracy_epoch": best_ba_epoch,
        "best_ba_epoch_checkpoint_status": "Not checked by this offline report; inspect the remote run.",
        "warning": "Best logged BA is retrospective; changing selection also changes weight resets during training.",
        "validation_manifest_sha256": sha256(annotations_path),
        "prediction_sha256": hashes, "history_rounded_from_log": history,
        "prediction_metrics": metrics,
    }
    timestamps = [datetime.strptime(r["valid_timestamp"], "%Y-%m-%d %H:%M:%S,%f")
                  for r in history if "valid_timestamp" in r]
    durations = [(b-a).total_seconds() for a,b in zip(timestamps, timestamps[1:])]
    report["epoch_interval_seconds"] = {"min": min(durations), "max": max(durations),
                                          "mean": sum(durations)/len(durations)}
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_report(report, output)
    print(json.dumps({"selected_epoch": selected_epoch,
                      "metrics": {e: {k: m[k] for k in ("balanced_accuracy", "macro_f1", "accuracy")}
                                  for e,m in metrics.items()}}, indent=2))


if __name__ == "__main__":
    main()
