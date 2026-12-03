"""Convert SN-GAR tracking shards with one TAR index per shard.

The pinned OSL converter opens/scans each archive twice per sample. This
wrapper preserves its sample reconstruction while reusing each archive index.
Only the single-input tracking representation is supported intentionally.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile


def convert_tracking(dataset_dir: Path, output_json_path: Path, output_media_root: Path) -> dict:
    import pandas as pd
    from opensportslib.tools.parquet_to_osl_json import _reconstruct_sample_from_row
    from opensportslib.tools._common import maybe_json_loads

    dataset_dir = Path(dataset_dir)
    output_json_path = Path(output_json_path)
    output_root = Path(output_media_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    rows = pd.read_parquet(dataset_dir / "metadata.parquet").sort_values("sample_index")
    if rows.empty or rows["sample_index"].duplicated().any():
        raise ValueError("Empty metadata or duplicate sample indices")
    header = maybe_json_loads(rows.iloc[0].get("header"), None)
    if not isinstance(header, dict):
        raise ValueError("Invalid dataset header")
    header = dict(header)
    header.pop("data", None)
    samples = {}
    hashes_path = output_json_path.with_suffix(".media-sha256.jsonl")
    hashes_temporary = hashes_path.with_suffix(".tmp")
    count = 0
    with hashes_temporary.open("w", encoding="utf-8") as hashes:
        for shard_name, group in rows.groupby("shard_name", sort=False):
            shard_component = Path(str(shard_name))
            if shard_component.name != str(shard_name):
                raise ValueError("Shard name must be a basename")
            with tarfile.open(dataset_dir / "shards" / shard_component, "r") as archive:
                members = {}
                for member in archive.getmembers():
                    if member.name in members:
                        raise ValueError(f"Duplicate TAR member: {member.name}")
                    members[member.name] = member
                for _, row in group.iterrows():
                    index = int(row["sample_index"])
                    key = f"{index:09d}"
                    sidecar = None
                    if f"{key}.json" in members:
                        member = members[f"{key}.json"]
                        if not member.isfile():
                            raise ValueError("Sidecar must be a regular file")
                        with archive.extractfile(member) as stream:
                            sidecar = json.load(stream)
                        if not isinstance(sidecar, dict):
                            raise ValueError("Sidecar JSON must be an object")
                    sample = _reconstruct_sample_from_row(row, sidecar=sidecar)
                    inputs = sample.get("inputs", [])
                    if len(inputs) != 1 or inputs[0].get("type") != "tracking_parquet":
                        raise ValueError("Expected exactly one tracking_parquet input")
                    relative = PurePosixPath(str(inputs[0]["path"]).replace("\\", "/"))
                    if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".parquet":
                        raise ValueError("Unsafe tracking input path")
                    destination = (output_root / str(relative)).resolve()
                    if not destination.is_relative_to(output_root):
                        raise ValueError("Tracking path escapes output directory")
                    member = members[f"{key}.0.parquet"]
                    if not member.isfile():
                        raise ValueError("Tracking TAR member must be a regular file")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    temporary = destination.with_suffix(".parquet.part")
                    digest = hashlib.sha256()
                    size = 0
                    with archive.extractfile(member) as source, temporary.open("wb") as target:
                        while chunk := source.read(1024 * 1024):
                            target.write(chunk)
                            digest.update(chunk)
                            size += len(chunk)
                    if size != member.size:
                        raise ValueError("Incomplete TAR member")
                    temporary.replace(destination)
                    hashes.write(json.dumps({"path": str(relative), "bytes": size,
                                             "sha256": digest.hexdigest()}) + "\n")
                    samples[index] = sample
                    count += 1
            print(f"Converted {shard_name}: {len(group)} clips ({count}/{len(rows)})", flush=True)
    header["data"] = [samples[int(index)] for index in rows["sample_index"]]
    temporary_json = output_json_path.with_suffix(".json.part")
    with temporary_json.open("w", encoding="utf-8") as stream:
        json.dump(header, stream, ensure_ascii=False, indent=2)
    temporary_json.replace(output_json_path)
    hashes_temporary.replace(hashes_path)
    return {"num_samples": len(samples), "extracted_media_files": count,
            "media_hashes": str(hashes_path)}
