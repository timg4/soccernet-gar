"""Stage test media by projected IDs/index/shard columns, without decoding labels."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile

from prepare_tracking_run import CLASSES, sha256

REPO = 'OpenSportsLab/SoccerNet-GAR'
COMMIT = '589eba2aaa71da6c3fda7c2e6396e9fd6610a369'
COLUMNS = ['sample_id', 'sample_index', 'shard_name']


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.part')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def blind_records(rows, expected_count):
    records, seen_ids, seen_indices = [], set(), set()
    for row in sorted(rows, key=lambda r: int(r['sample_index'])):
        sid, index, shard = row['sample_id'], int(row['sample_index']), str(row['shard_name'])
        if not isinstance(sid, str) or not re.fullmatch(r'test_\d{6}', sid):
            raise ValueError('Unexpected test ID format')
        if sid in seen_ids or index in seen_indices or index < 0:
            raise ValueError('Duplicate/invalid test routing')
        if Path(shard).name != shard or not re.fullmatch(r'shard-\d{6}\.tar', shard):
            raise ValueError('Unsafe shard name')
        seen_ids.add(sid)
        seen_indices.add(index)
        records.append({'id': sid, 'index': index, 'shard': shard,
            'input': {'type': 'tracking_parquet', 'path': f'media/{sid}.parquet'}})
    if len(records) != expected_count or seen_indices != set(range(expected_count)):
        raise ValueError('Incomplete expected test routing')
    return records


def projected_records(metadata, expected_count):
    import pyarrow.parquet as pq
    # Never request sample_payload/header: both can carry source annotations.
    parquet = pq.ParquetFile(metadata)
    if parquet.metadata.num_rows != expected_count:
        raise ValueError('Unexpected test row count')
    return blind_records(parquet.read(columns=COLUMNS, use_threads=False).to_pylist(), expected_count)


def plan_or_stage(run, stage):
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq
    frozen = json.loads((run / 'candidate-freeze.json').read_text())
    if frozen['dataset_commit'] != COMMIT or set(frozen['classes']) != CLASSES:
        raise ValueError('Different selected candidate/dataset')
    checkpoint = Path(frozen['checkpoint'])
    if sha256(checkpoint) != frozen['checkpoint_sha256']:
        raise ValueError('Selected checkpoint changed')
    selected = run / 'test-source-plan.json'
    if selected.exists():
        source = json.loads(selected.read_text())
        if source['script_sha256'] != sha256(Path(__file__)) or source['candidate_freeze_sha256'] != sha256(run / 'candidate-freeze.json'):
            raise ValueError('Changed staging plan')
    else:
        info = HfApi().dataset_info(REPO, revision=COMMIT, files_metadata=True)
        if info.sha != COMMIT:
            raise ValueError('Different immutable source revision')
        files = [{'path': f.rfilename, 'bytes': f.size} for f in info.siblings
            if f.rfilename == 'test/metadata.parquet' or re.fullmatch(r'test/shards/shard-\d{6}\.tar', f.rfilename)]
        if len(files) != 4:
            raise ValueError('Expected one metadata file and three media shards')
        source = {'repo_id': REPO, 'commit': COMMIT, 'files': files,
            'metadata_columns_allowed': COLUMNS, 'ground_truth_columns_decoded': False,
            'source_json_sidecars_read': False, 'candidate_freeze_sha256': sha256(run / 'candidate-freeze.json'),
            'script_sha256': sha256(Path(__file__))}
        with selected.open('x') as stream:
            json.dump(source, stream, indent=2)
    if not stage:
        print(json.dumps({'planned': True, 'source_bytes': sum(f['bytes'] for f in source['files']),
            'allowed_columns': COLUMNS, 'plan_sha256': sha256(selected)}, indent=2))
        return
    completed = run / 'blind-test' / 'stage-complete.json'
    if completed.exists():
        report = json.loads(completed.read_text())
        if report['source_plan_sha256'] != sha256(selected) or not report['complete']:
            raise ValueError('Changed completed stage')
        for name, expected in report['files_sha256'].items():
            if sha256(completed.parent / name) != expected:
                raise ValueError('Changed staged artifact')
        print(json.dumps({'already_staged': True, 'clips': report['clips']}))
        return
    paths, raw_hashes = {}, {}
    for entry in source['files']:
        path = Path(hf_hub_download(REPO, entry['path'], repo_type='dataset', revision=COMMIT))
        if path.stat().st_size != entry['bytes']:
            raise ValueError('Incomplete source download')
        paths[entry['path']] = path
        raw_hashes[entry['path']] = sha256(path)
        print('Downloaded verified source:', entry['path'], flush=True)
    records = projected_records(paths['test/metadata.parquet'], frozen['expected_test_clips'])
    root = completed.parent
    (root / 'media').mkdir(parents=True, exist_ok=True)
    media_proofs = []
    for shard in sorted({r['shard'] for r in records}):
        with tarfile.open(paths['test/shards/' + shard], 'r') as archive:
            members = archive.getmembers()
            by_name = {m.name: m for m in members}
            if len(by_name) != len(members):
                raise ValueError('Duplicate archive member')
            for record in [r for r in records if r['shard'] == shard]:
                member = by_name[f"{record['index']:09d}.0.parquet"]
                if not member.isfile():
                    raise ValueError('Media member must be a regular file')
                destination = root / record['input']['path']
                if not destination.resolve().is_relative_to(root.resolve()):
                    raise ValueError('Media leaves private inference directory')
                temporary = destination.with_suffix('.parquet.part')
                digest, size = hashlib.sha256(), 0
                with archive.extractfile(member) as reader, temporary.open('wb') as writer:
                    while chunk := reader.read(1024*1024):
                        writer.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
                if size != member.size or pq.ParquetFile(temporary).metadata.num_rows != 16:
                    raise ValueError('Incomplete media or noncanonical frame count')
                temporary.replace(destination)
                media_proofs.append({'id': record['id'], 'path': record['input']['path'],
                    'bytes': size, 'sha256': digest.hexdigest(), 'rows': 16})
        print('Staged media shard:', shard, flush=True)
    document = {'version': '2.0', 'task': 'action_classification',
        'dataset_name': 'sngar_label_blind_inference',
        'labels': {'action': {'type': 'single_label', 'labels': frozen['classes']}},
        'data': [{'id': r['id'], 'inputs': [r['input']]} for r in records]}
    if any('labels' in row or 'metadata' in row for row in document['data']):
        raise ValueError('Blind manifest must contain only IDs and media paths')
    write_json(root / 'inputs.json', document)
    write_json(root / 'expected-ids.json', [r['id'] for r in records])
    write_json(root / 'media-proof.json', media_proofs)
    report = {'complete': True, 'clips': len(records), 'source_plan_sha256': sha256(selected),
        'metadata_columns_decoded': COLUMNS, 'ground_truth_columns_decoded': False,
        'source_json_sidecars_read': False, 'model_training_performed': False,
        'raw_source_sha256': raw_hashes, 'files_sha256': {name: sha256(root / name)
            for name in ['inputs.json', 'expected-ids.json', 'media-proof.json']}}
    write_json(completed, report)
    print(json.dumps({k: report[k] for k in ['complete', 'clips', 'ground_truth_columns_decoded', 'source_json_sidecars_read']}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--stage', action='store_true')
    args = parser.parse_args()
    plan_or_stage(args.run_dir.resolve(), args.stage)
