"""Protect the replay from unintended data access and false equivalence claims."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_tracking_run import CLASSES, sha256
from replay_tracking_validation import prepare_replay, compare_predictions


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.valid = self.root / "valid.json"
        self.rows = {"data": [
            {"id": str(i), "labels": {"action": {"label": label, "confidence": .8}}}
            for i,label in enumerate(sorted(CLASSES))]}
        self.valid.write_text(json.dumps(self.rows))
        self.checkpoint = self.root / "checkpoints/best/best_epoch_1.pt"
        self.checkpoint.parent.mkdir(parents=True)
        self.checkpoint.write_bytes(b"fixture; never loaded by pure config checks")
        self.config = {"DATA": {"common": {"classes": sorted(CLASSES), "splits": {
            name: {"annotation_path": str(self.valid), "source_path": str(self.root)}
            for name in ("valid", "test")}}}, "SYSTEM": {"paths": {}}}
        (self.checkpoint.parent / "config.yaml").write_text(yaml.safe_dump(self.config))
        (self.root / "result.json").write_text(json.dumps({"checkpoint": str(self.checkpoint)}))
        self.write_config()

    def write_config(self):
        path = self.root / "config.yaml"
        path.write_text(yaml.safe_dump(self.config))
        (self.root / "manifest-audit.json").write_text(json.dumps({
            "config_sha256": sha256(path),
            "valid": {"path": str(self.valid), "sha256": sha256(self.valid)}}))

    def test_replay_keeps_media_and_class_order_but_isolates_outputs(self):
        config, checkpoint, valid, _ = prepare_replay(self.root, self.root / "replay")
        self.assertEqual(checkpoint, self.checkpoint)
        self.assertEqual(valid, self.valid)
        self.assertEqual(config["DATA"], self.config["DATA"] | {
            "common": self.config["DATA"]["common"] | {"num_classes": 10}})
        self.assertEqual(config["SYSTEM"]["paths"]["save_dir"], str(self.root / "replay/framework"))

    def test_replay_rejects_real_test_slot_and_changed_manifest(self):
        self.config["DATA"]["common"]["splits"]["test"]["annotation_path"] = str(self.root / "test.json")
        self.write_config()
        with self.assertRaisesRegex(ValueError, "Development test slot"):
            prepare_replay(self.root, self.root / "replay")
        self.valid.write_text("changed")
        with self.assertRaisesRegex(ValueError, "manifest changed"):
            prepare_replay(self.root, self.root / "replay")

    def test_comparison_reports_actual_mismatches(self):
        replayed = deepcopy(self.rows)
        replayed["data"].reverse()
        self.assertTrue(compare_predictions(self.rows, self.rows, replayed)["labels_match_historical_epoch"])
        replayed["data"][0]["labels"]["action"]["label"] = replayed["data"][1]["labels"]["action"]["label"]
        report = compare_predictions(self.rows, self.rows, replayed)
        self.assertEqual(report["label_mismatches"], 1)
        self.assertAlmostEqual(report["balanced_accuracy_difference"], -.1)


if __name__ == "__main__":
    unittest.main()
