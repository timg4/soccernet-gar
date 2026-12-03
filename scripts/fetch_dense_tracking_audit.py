"""Fetch only one preselected official TRAIN tracking clip, with bounded TAR seeks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    from huggingface_hub import HfFileSystem, hf_hub_download
    import pyarrow.parquet as pq

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    if plan['sample_id'] != 'train_025108':
        raise ValueError('Only the fixed, previously inspected training clip is authorized')
    sid, repo, rev = plan['sample_id'], plan['repository'], plan['dense_revision']
    if a.output.exists():
        raise ValueError('Refusing to overwrite a retrieval')
    manifest = json.loads(a.manifest.read_text())
    if manifest.get('hf_split') != 'train':
        raise ValueError('Not an official TRAIN manifest')
    old = [r for r in manifest['data'] if r['id'] == sid]
    if len(old) != 1:
        raise ValueError('Ambiguous sampled clip')
    inputs = [r for r in old[0]['inputs'] if r['type'] == 'tracking_parquet']
    if len(inputs) != 1:
        raise ValueError('Ambiguous sampled input')
    old_path = Path(inputs[0]['path'])
    # Some manifests use relative input paths. Resolve only inside its media root.
    if not old_path.is_absolute():
        old_path = a.manifest.parent / old_path
    mp = Path(hf_hub_download(repo, 'train/shard_manifest.parquet', repo_type='dataset', revision=rev, token=True))
    fields = ['sample_id', 'shard_name', 'input_type', 'status', 'wds_member']
    rows = pq.read_table(mp, columns=fields).to_pylist()
    matches = [r for r in rows if r['sample_id'] == sid]
    if len(matches) != 1 or matches[0]['input_type'] != 'tracking_parquet' or matches[0]['status'] != 'ok':
        raise ValueError('Invalid dense media reference')
    entry = matches[0]
    if entry['wds_member'] != '000025108.0.parquet' or entry['shard_name'] != 'shard-000002.tar':
        raise ValueError('Unexpected dense media routing')
    a.output.mkdir(parents=True, exist_ok=False)
    fs = HfFileSystem(token=True)
    remote_path = f'datasets/{repo}@{rev}/train/shards/{entry["shard_name"]}'
    found = False
    with fs.open(remote_path, 'rb', block_size=4096, cache_type='readahead') as remote:
        with tarfile.open(fileobj=remote, mode='r:') as archive:
            for count, member in enumerate(archive, 1):
                if count > 2000:
                    raise ValueError('Seek budget reached; stop instead of fetching a full shard')
                if member.name != entry['wds_member']:
                    continue
                if not member.isfile() or not 0 < member.size <= 2*1024*1024:
                    raise ValueError('Unexpected tracking member size/type')
                contents = archive.extractfile(member).read(member.size + 1)
                if len(contents) != member.size:
                    raise ValueError('Incomplete member')
                dense_path = a.output / 'dense.parquet'
                dense_path.write_bytes(contents)
                offset, size, found = member.offset_data, member.size, True
                break
    if not found:
        raise ValueError('Selected dense clip absent within seek budget')
    # Keep an exact private copy; raw parquet is never published or rewritten.
    sampled_path = a.output / 'sampled.parquet'
    sampled_path.write_bytes(old_path.read_bytes())
    report = dict(sample_id=sid, repository=repo, dense_revision=rev,
                  sampled_revision=plan['sampled_revision'], source_split='train',
                  shard=entry['shard_name'], member=entry['wds_member'],
                  member_offset=offset, member_size=size, members_inspected=count,
                  dense_sha256=digest(dense_path), sampled_sha256=digest(sampled_path),
                  plan_sha256=digest(a.plan), manifest_sha256=digest(a.manifest),
                  shard_manifest_sha256=digest(mp), script_sha256=digest(__file__),
                  original_sampled_path=str(old_path),
                  schema_dense=pq.ParquetFile(dense_path).schema_arrow.names,
                  schema_sampled=pq.ParquetFile(sampled_path).schema_arrow.names,
                  videos_fetched=False, official_validation_used=False, official_test_used=False)
    (a.output / 'retrieval.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
