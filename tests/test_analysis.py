"""Guard against plausible but incorrect scores from misaligned IDs/classes."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_tracking_run import evaluate, parse_log
from prepare_tracking_run import CLASSES


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.annotations = {"data": [
            {"id": str(i), "labels": {"action": {"label": label}},
             "metadata": {"game_id": "game"}}
            for i,label in enumerate(sorted(CLASSES))]}

    def test_scores_join_ids_not_row_order(self):
        predictions = deepcopy(self.annotations)
        predictions["data"].reverse()
        score = evaluate(self.annotations, predictions)
        self.assertEqual(score["balanced_accuracy"], 1)
        self.assertEqual(score["macro_f1"], 1)

    def test_one_error_has_correct_macro_metrics(self):
        predictions = deepcopy(self.annotations)
        predictions["data"][0]["labels"] = deepcopy(predictions["data"][1]["labels"])
        score = evaluate(self.annotations, predictions)
        self.assertAlmostEqual(score["balanced_accuracy"], .9)
        self.assertAlmostEqual(score["macro_f1"], (8 + 2/3)/10)
        self.assertEqual(score["per_class"][0]["correct"], 0)

    def test_missing_and_duplicate_predictions_fail(self):
        predictions = deepcopy(self.annotations)
        predictions["data"].pop()
        with self.assertRaisesRegex(ValueError, "complete validation"):
            evaluate(self.annotations, predictions)
        predictions["data"].append(deepcopy(predictions["data"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate(self.annotations, predictions)

    def test_unknown_class_fails(self):
        predictions = deepcopy(self.annotations)
        predictions["data"][0]["labels"]["action"]["label"] = "TACKLE"
        with self.assertRaisesRegex(ValueError, "Unknown class"):
            evaluate(self.annotations, predictions)

    def test_log_preserves_unlogged_final_epoch(self):
        rows = parse_log("Epoch 1/2\nTrain Loss: 1.2 | Train Bal Acc: 0.3\nVal Loss: 1.3 | Val Bal Acc: 0.4\nEpoch 2/2\nEarly stopping")
        self.assertEqual(rows[0]["valid_balanced_accuracy"], .4)
        self.assertEqual(rows[1], {"epoch": 2})


if __name__ == "__main__":
    unittest.main()
