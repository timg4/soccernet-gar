"""Pin and download only the training and validation tracking representations."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

REPO = "OpenSportsLab/SoccerNet-GAR"
SPLITS = ("train", "valid")


def save(path: Path, record: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--stage", action="store_true")
    mode.add_argument("--download", action="store_true")
    args = parser.parse_args()
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / "download-lock.json"
    from huggingface_hub import HfApi, get_token

    if not get_token():
        raise RuntimeError("Hugging Face login required: run hf auth login in your terminal")
    if args.plan:
        if lock_path.exists():
            print(lock_path.read_text(encoding="utf-8"))
            return
        info = HfApi().dataset_info(REPO, revision="tracking", files_metadata=True)
        commit = info.sha
        if not re.fullmatch(r"[0-9a-f]{40}", commit or ""):
            raise RuntimeError("Hub did not resolve tracking to an immutable commit")
        files = [
            {"path": item.rfilename, "bytes": item.size}
            for item in info.siblings
            if any(item.rfilename.startswith(f"{split}/") for split in SPLITS)
        ]
        for split in SPLITS:
            if not any(item["path"] == f"{split}/metadata.parquet" for item in files):
                raise RuntimeError(f"Missing {split} metadata in the pinned release")
        record = {
            "repo_id": REPO, "branch": "tracking", "commit": commit,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "splits": list(SPLITS), "source_files": files,
            "source_bytes": sum(item["bytes"] or 0 for item in files),
            "size_note": "source downloads only; extraction requires additional space",
            "completed": {},
        }
        save(lock_path, record)
        print(json.dumps(record, indent=2))
        return

    record = json.loads(lock_path.read_text(encoding="utf-8"))
    if record["repo_id"] != REPO or record["splits"] != list(SPLITS):
        raise RuntimeError("Unexpected download plan")
    commit = record["commit"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError("Invalid pinned commit")
    source_dir = root / "sources" / commit
    if args.stage:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=REPO, repo_type="dataset", revision=commit,
            allow_patterns=[item["path"] for item in record["source_files"]],
            local_dir=str(source_dir), max_workers=2,
        )
        for item in record["source_files"]:
            path = source_dir / item["path"]
            if not path.is_file() or (item["bytes"] is not None and path.stat().st_size != item["bytes"]):
                raise RuntimeError(f"Staged source file missing or wrong size: {item['path']}")
        record["staged"] = {"path": str(source_dir), "file_count": len(record["source_files"])}
        save(lock_path, record)
        print(json.dumps({"status": "staged", "commit": commit, **record["staged"]}, indent=2))
        return
    snapshot_root = root / "snapshots" / commit
    alias = root / "tracking"
    if (alias.exists() or alias.is_symlink()) and alias.resolve() != snapshot_root.resolve():
        raise RuntimeError("tracking path already points to other data; refusing to replace it")
    from opensportslib.tools.hf_transfer import (
        download_dataset_split_from_hf,
        write_hf_source_metadata_to_dataset_json,
    )

    for split in SPLITS:
        manifest = snapshot_root / split / f"{split}.json"
        previous = record["completed"].get(split)
        if previous and manifest.is_file():
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            if digest == previous["manifest_sha256"]:
                print(f"Already completed: {split}", flush=True)
                continue
            raise RuntimeError(f"Completed {split} manifest has changed")
        if record.get("staged"):
            from fast_tracking_conversion import convert_tracking
            manifest.parent.mkdir(parents=True, exist_ok=True)
            conversion = convert_tracking(
                dataset_dir=source_dir / split, output_json_path=manifest,
                output_media_root=manifest.parent,
            )
            write_hf_source_metadata_to_dataset_json(
                str(manifest), repo_id=REPO, branch="tracking", split=split,
                source_format="parquet", commit=commit,
            )
            result = {"commit": commit, "json_path": str(manifest),
                      "num_samples": conversion.get("num_samples"),
                      "extracted_media_count": conversion.get("extracted_media_files")}
        else:
            result = download_dataset_split_from_hf(
                repo_id=REPO, revision=commit, split=split,
                output_dir=str(root / "snapshots"), download_format="parquet",
                progress_cb=lambda message: print(message, flush=True),
            )
        if result.get("commit") != commit or Path(result["json_path"]).resolve() != manifest:
            raise RuntimeError("Downloader returned an unexpected revision or manifest path")
        record["completed"][split] = {
            "manifest": str(manifest),
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "samples": result.get("num_samples"),
            "extracted_media": result.get("extracted_media_count"),
        }
        save(lock_path, record)
    if not alias.is_symlink():
        alias.symlink_to(snapshot_root, target_is_directory=True)
    print(json.dumps({"status": "downloaded", "commit": commit,
                      "tracking_root": str(alias), "completed": record["completed"]}, indent=2))


if __name__ == "__main__":
    main()
