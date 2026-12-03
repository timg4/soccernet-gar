"""The long reference job must reject a failed or invalid smoke checkpoint."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_tracking import validate_smoke


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch needed for checkpoint checks")
class SmokeGateTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.checkpoint = self.root / "best.pt"
        self.state = {"monitor": "loss", "best_metric": 2.1,
                      "state_dict": {"weight": torch.ones(2)}}
        self.write()

    def write(self):
        self.torch.save(self.state, self.checkpoint)
        (self.root / "result.json").write_text(json.dumps(
            {"phase": "smoke", "checkpoint": str(self.checkpoint)}))

    def test_valid_smoke_checkpoint_passes(self):
        report = validate_smoke(self.root)
        self.assertEqual(report["validation_loss"], 2.1)

    def test_non_finite_validation_or_weights_fail(self):
        self.state["best_metric"] = float("nan")
        self.write()
        with self.assertRaisesRegex(RuntimeError, "validation loss"):
            validate_smoke(self.root)
        self.state["best_metric"] = 2.1
        self.state["state_dict"]["weight"][0] = float("inf")
        self.write()
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            validate_smoke(self.root)

    def test_missing_checkpoint_fails(self):
        self.checkpoint.unlink()
        with self.assertRaisesRegex(RuntimeError, "missing"):
            validate_smoke(self.root)


if __name__ == "__main__":
    unittest.main()
