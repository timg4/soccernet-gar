"""Compare the optimized extractor with the pinned upstream converter."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fast_tracking_conversion import convert_tracking


@unittest.skipUnless(importlib.util.find_spec("opensportslib"), "Run equivalence checks in the pinned MUSICA environment")
class ConversionTests(unittest.TestCase):
    def make_source(self, root, unsafe=False):
        import pandas as pd
        source = root / "source"
        (source / "shards").mkdir(parents=True)
        header = {"version": "2.0", "task": "action_classification", "metadata": {"fixture": True}}
        rows = []
        with tarfile.open(source / "shards/part-000.tar", "w") as archive:
            for i in range(3):
                sample = {"id": f"train_{i:06d}", "inputs": [{"type": "tracking_parquet",
                          "path": "../escape.parquet" if unsafe else f"train/clip_{i:06d}.parquet"}],
                          "labels": {"action": {"label": "PASS"}}, "metadata": {"game_id": str(i)}}
                rows.append({"sample_id": sample["id"], "sample_index": i,
                             "shard_name": "part-000.tar", "header": json.dumps(header),
                             "sample_payload": json.dumps(sample)})
                payload = f"tracking payload {i}".encode()
                info = tarfile.TarInfo(f"{i:09d}.0.parquet")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
                # Sidecar precedence must remain identical to upstream.
                sidecar = json.dumps({**sample, "metadata": {"game_id": str(i), "sidecar": True}}).encode()
                info = tarfile.TarInfo(f"{i:09d}.json")
                info.size = len(sidecar)
                archive.addfile(info, io.BytesIO(sidecar))
        pd.DataFrame(rows).to_parquet(source / "metadata.parquet", index=False)
        return source

    def test_annotation_and_media_equivalence(self):
        from opensportslib.tools.parquet_to_osl_json import convert_parquet_to_json
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = self.make_source(root)
            reference, fast = root / "reference", root / "fast"
            convert_parquet_to_json(source, reference / "train.json", extract_media=True, output_media_root=reference)
            result = convert_tracking(source, fast / "train.json", fast)
            self.assertEqual(json.loads((reference / "train.json").read_text()),
                             json.loads((fast / "train.json").read_text()))
            self.assertEqual(result["extracted_media_files"], 3)
            for i in range(3):
                path = Path(f"train/clip_{i:06d}.parquet")
                self.assertEqual((reference / path).read_bytes(), (fast / path).read_bytes())

    def test_input_path_cannot_escape_output_directory(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = self.make_source(root, unsafe=True)
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                convert_tracking(source, root / "fast/train.json", root / "fast")
            self.assertFalse((root / "escape.parquet").exists())


if __name__ == "__main__":
    unittest.main()
