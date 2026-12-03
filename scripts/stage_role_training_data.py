"""Pin and retrieve only official TRAIN tracking archives needed for role audit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import time


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    from huggingface_hub import hf_hub_download
    import pyarrow as pa
    import pyarrow.parquet as pq
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['plan','manifest','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();plan=json.loads(a.plan.read_text())
    if sha(__file__)!=plan['program_sha256']['scripts/stage_role_training_data.py']:raise ValueError('Staging program changed')
    if sha(a.manifest)!=plan['original_manifest_sha256']:raise ValueError('Original TRAIN manifest changed')
    source=json.loads(a.manifest.read_text())
    if source.get('hf_split')!='train' or plan['split']!='train':raise ValueError('Only official TRAIN allowed')
    if a.output.exists():raise ValueError('Never overwrite a staging report')
    total=sum(f['bytes'] for f in plan['files'])
    if shutil.disk_usage(a.output.parent).free<total+1024**3:raise ValueError('Insufficient space for pinned TRAIN archives')
    a.output.mkdir(parents=True)
    start=time.perf_counter();paths={}
    def retrieve(spec):
        if not re.fullmatch(r'train/(metadata.parquet|shard_manifest.parquet|shards/shard-00000[0-4].tar)',spec['path']):
            raise ValueError('File outside authorized TRAIN scope')
        path=Path(hf_hub_download(plan['repository'],spec['path'],repo_type='dataset',revision=plan['dense_revision'],token=True))
        if path.stat().st_size!=spec['bytes'] or sha(path)!=spec['sha256']:raise ValueError('Pinned file bytes differ: '+spec['path'])
        print(json.dumps({'verified':spec['path'],'bytes':spec['bytes']}),flush=True)
        return spec['path'],str(path)
    # Check the much smaller identity metadata before retrieving bulk tracking.
    for spec in plan['files'][:2]:
        name,path=retrieve(spec);paths[name]=path
    meta=pq.read_table(paths['train/metadata.parquet'],columns=['sample_id','sample_payload','shard_name']).to_pylist()
    refs=pq.read_table(paths['train/shard_manifest.parquet'],columns=['sample_id','shard_name','input_type','status','wds_member']).to_pylist()
    old={r['id']:r for r in source['data']};by_id={r['sample_id']:r for r in refs}
    if len(old)!=plan['samples'] or len(meta)!=plan['samples'] or len(by_id)!=len(refs) or set(by_id)!=set(old):
        raise ValueError('Dense/original TRAIN identity coverage differs')
    rows=[];seen=set()
    for row in meta:
        sid=row['sample_id']
        if sid in seen or sid not in old:raise ValueError('Duplicate/foreign dense identity')
        seen.add(sid);payload=json.loads(row['sample_payload']);original=old[sid];ref=by_id[sid]
        if payload['id']!=sid or payload['labels']!=original['labels']:raise ValueError('Different sample labels/identity')
        game=str(original['metadata']['game_id'])
        if str(payload['metadata']['game_id'])!=game:raise ValueError('Different source game')
        c=payload['metadata']['conversion']
        if c['reference_sample_id']!=sid or c['reference_hf_commit']!=plan['original_revision']:
            raise ValueError('Different published original reference')
        if Path(c['source_path']).stem!=game:raise ValueError('Published dense source belongs to different game')
        expected_member=f"{int(sid.split('_')[1]):09d}.0.parquet"
        if ref['input_type']!='tracking_parquet' or ref['status']!='ok' or ref['wds_member']!=expected_member or ref['shard_name']!=row['shard_name']:
            raise ValueError('Invalid dense member routing')
        frames=c['sampled_frame_numbers']
        if len(frames)!=16 or c['frame_interval']!=1 or c['reference_frame_interval']!=9:
            raise ValueError('Unexpected native frame mapping')
        inputs=[v for v in original['inputs'] if v['type']=='tracking_parquet']
        if len(inputs)!=1:raise ValueError('Ambiguous original input')
        original_path=(a.manifest.parent/inputs[0]['path']).resolve()
        if not original_path.is_relative_to(a.manifest.parent.resolve()):raise ValueError('Original path escapes TRAIN')
        rows.append(dict(id=sid,game=game,label=original['labels']['action']['label'],
                         shard=ref['shard_name'],member=ref['wds_member'],original_path=str(original_path),
                         original_sha256=c['reference_sha256'],sampled_frames=frames,
                         window_slots=c['window_slots']))
    if seen!=set(old):raise ValueError('Incomplete metadata coverage')
    route=a.output/'routing.parquet';pq.write_table(pa.Table.from_pylist(rows),route)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for name,path in pool.map(retrieve,plan['files'][2:]):paths[name]=path
    report=dict(complete=True,plan_sha256=sha(a.plan),manifest_sha256=sha(a.manifest),
                dense_revision=plan['dense_revision'],files=paths,pinned_file_specs=plan['files'],
                routing=str(route),routing_sha256=sha(route),samples=len(rows),games=len({r['game'] for r in rows}),
                classes=len({r['label'] for r in rows}),download_scope='only official TRAIN tracking archives and identity metadata',
                total_bytes=total,elapsed_seconds=time.perf_counter()-start,script_sha256=sha(__file__),
                videos_downloaded=False,official_validation_used=False,official_test_used=False,model_training=False)
    (a.output/'stage-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ['complete','samples','games','classes','total_bytes','elapsed_seconds']}),flush=True)


if __name__=='__main__':main()
