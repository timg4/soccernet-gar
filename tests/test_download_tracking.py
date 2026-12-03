"""Check revision pinning and exclusion of the test split without real downloads."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import download_tracking

COMMIT = "a" * 40


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.hub = ModuleType("huggingface_hub")
        self.hub.get_token = lambda: "test-only-placeholder"
        self.hub.HfApi = lambda: SimpleNamespace(dataset_info=lambda *a, **k: SimpleNamespace(
            sha=COMMIT, siblings=[
                SimpleNamespace(rfilename="train/metadata.parquet", size=100),
                SimpleNamespace(rfilename="valid/metadata.parquet", size=200),
                SimpleNamespace(rfilename="test/metadata.parquet", size=999),
            ],
        ))
        self.patch = patch.dict(sys.modules, {"huggingface_hub": self.hub})
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def invoke(self, flag):
        with patch.object(sys, "argv", ["download_tracking", "--output-root", str(self.root), flag]):
            with contextlib.redirect_stdout(io.StringIO()):
                download_tracking.main()

    def test_plan_contains_only_development_files_and_fixed_revision(self):
        self.invoke("--plan")
        record = json.loads((self.root / "download-lock.json").read_text())
        self.assertEqual(record["commit"], COMMIT)
        self.assertEqual(record["splits"], ["train", "valid"])
        self.assertEqual(record["source_bytes"], 300)
        self.assertTrue(all(not item["path"].startswith("test/") for item in record["source_files"]))

    @unittest.skipIf(os.name == "nt", "Linux symlink lifecycle is checked on MUSICA")
    def test_download_uses_lock_even_if_branch_moves_and_resumes_completed_splits(self):
        self.invoke("--plan")
        self.hub.HfApi = lambda: self.fail("Download must use the lock, not resolve the branch again")
        calls = []

        def fake_download(**kwargs):
            calls.append(kwargs)
            manifest = Path(kwargs["output_dir"]) / kwargs["revision"] / kwargs["split"] / f"{kwargs['split']}.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text('{}')
            return {"commit": kwargs["revision"], "json_path": str(manifest),
                    "num_samples": 1, "extracted_media_count": 1}

        package = ModuleType("opensportslib")
        package.__path__ = []
        tools = ModuleType("opensportslib.tools")
        tools.__path__ = []
        transfer = ModuleType("opensportslib.tools.hf_transfer")
        transfer.download_dataset_split_from_hf = fake_download
        transfer.convert_parquet_to_json = lambda **kwargs: self.fail("No staged conversion expected")
        transfer.write_hf_source_metadata_to_dataset_json = lambda *a, **k: None
        with patch.dict(sys.modules, {"opensportslib": package, "opensportslib.tools": tools,
                                      "opensportslib.tools.hf_transfer": transfer}):
            self.invoke("--download")
            self.invoke("--download")
        self.assertEqual([call["split"] for call in calls], ["train", "valid"])
        self.assertTrue(all(call["revision"] == COMMIT for call in calls))
        self.assertEqual((self.root / "tracking").resolve(), self.root / "snapshots" / COMMIT)

    def test_existing_data_directory_is_not_replaced(self):
        self.invoke("--plan")
        (self.root / "tracking").mkdir()
        with self.assertRaisesRegex(RuntimeError, "refusing to replace"):
            self.invoke("--download")


if __name__ == "__main__":
    unittest.main()
