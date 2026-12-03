"""Check development-data isolation and preservation of the reference recipe."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_tracking_run import CLASSES, prepare


class PrepareRunTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="gar test ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "tracking"
        self.rows = {}
        for split in ("train", "valid"):
            self.rows[split] = [
                {"id": f"{split}_{i:06d}", "labels": {"action": {"label": label}},
                 "metadata": {"game_id": f"{split}_game_{i % 3}"}}
                for i, label in enumerate(sorted(CLASSES))
            ]
            self.write_split(split)
        # Deliberately invalid: any attempt to read the real test fails.
        test_dir = self.data / "test"
        test_dir.mkdir()
        (test_dir / "test.json").write_text("MUST NOT BE READ", encoding="utf-8")

    def write_split(self, split):
        directory = self.data / split
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{split}.json").write_text(
            json.dumps({"version": "2.0", "task": "action_classification",
                        "data": self.rows[split]}), encoding="utf-8"
        )

    def test_baseline_preserves_recipe_and_excludes_real_test(self):
        target = self.root / "baseline"
        prepare(self.data, target, 42, "baseline")
        generated = yaml.safe_load((target / "config.yaml").read_text(encoding="utf-8"))
        reference = yaml.safe_load((ROOT / "configs/upstream_tracking.yaml").read_text(encoding="utf-8"))
        self.assertEqual(generated["MODEL"], reference["MODEL"])
        self.assertEqual(generated["TRAIN"], reference["TRAIN"])
        self.assertEqual(generated["DATA"]["inputs"], reference["DATA"]["inputs"])
        splits = generated["DATA"]["common"]["splits"]
        self.assertEqual(splits["test"], splits["valid"])
        self.assertNotIn(str(self.data / "test"), (target / "config.yaml").read_text())
        self.assertEqual(generated["SYSTEM"]["gpu"]["count"], 1)

    def test_smoke_is_explicitly_separate_from_reference(self):
        target = self.root / "smoke"
        report = prepare(self.data, target, 43, "smoke")
        config = yaml.safe_load((target / "config.yaml").read_text(encoding="utf-8"))
        self.assertEqual(report["phase"], "smoke")
        self.assertEqual(config["TRAIN"]["epochs"], 1)
        self.assertEqual(config["TRAIN"]["sampling"]["samples_per_class"], 32)
        self.assertEqual(config["SYSTEM"]["reproducibility"]["seed"], 43)

    def test_balanced_accuracy_variant_changes_only_selection(self):
        reference_dir, variant_dir = self.root / "reference", self.root / "ba"
        prepare(self.data, reference_dir, 42, "baseline")
        report = prepare(self.data, variant_dir, 42, "baseline", "balanced_accuracy")
        reference = yaml.safe_load((reference_dir / "config.yaml").read_text())
        variant = yaml.safe_load((variant_dir / "config.yaml").read_text())
        expected = deepcopy(reference["TRAIN"])
        expected["selection"].update(monitor="balanced_accuracy", mode="max")
        self.assertEqual(variant["TRAIN"], expected)
        self.assertEqual(variant["MODEL"], reference["MODEL"])
        self.assertEqual(variant["DATA"], reference["DATA"])
        self.assertEqual(report["experiment"], "E01")
        with self.assertRaisesRegex(ValueError, "Smoke gate"):
            prepare(self.data, self.root / "invalid-smoke", 42, "smoke", "balanced_accuracy")

    def test_rejects_overlapping_split_ids(self):
        self.rows["valid"][0]["id"] = self.rows["train"][0]["id"]
        self.write_split("valid")
        with self.assertRaisesRegex(ValueError, "overlap"):
            prepare(self.data, self.root / "run", 42, "baseline")

    def test_rejects_same_game_with_different_sample_ids(self):
        self.rows["valid"][0]["metadata"]["game_id"] = self.rows["train"][0]["metadata"]["game_id"]
        self.write_split("valid")
        with self.assertRaisesRegex(ValueError, "games overlap"):
            prepare(self.data, self.root / "run", 42, "baseline")

    def test_missing_game_id_fails(self):
        del self.rows["train"][0]["metadata"]
        self.write_split("train")
        with self.assertRaisesRegex(ValueError, "Missing game_id"):
            prepare(self.data, self.root / "run", 42, "baseline")

    def test_rejects_duplicates_and_unknown_labels(self):
        original = deepcopy(self.rows["train"])
        self.rows["train"].append(deepcopy(self.rows["train"][0]))
        self.write_split("train")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            prepare(self.data, self.root / "run", 42, "baseline")
        self.rows["train"] = original
        self.rows["train"][0]["labels"]["action"]["label"] = "TACKLE"
        self.write_split("train")
        with self.assertRaisesRegex(ValueError, "Unexpected label"):
            prepare(self.data, self.root / "run", 42, "baseline")

    def test_refuses_to_overwrite_a_run(self):
        target = self.root / "run"
        prepare(self.data, target, 42, "baseline")
        with self.assertRaisesRegex(ValueError, "empty"):
            prepare(self.data, target, 43, "baseline")

    def test_missing_validation_class_fails(self):
        self.rows["valid"].pop()
        self.write_split("valid")
        with self.assertRaisesRegex(ValueError, "Classes missing"):
            prepare(self.data, self.root / "run", 42, "baseline")


if __name__ == "__main__":
    unittest.main()
