"""Audit a role-only graph overlay over every original official TRAIN clip."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import io
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import numpy as np

from audit_gnn_graphs import graph_counts,add_rates
from stage_role_training_data import sha

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
ROLE_CODES={'':0,None:0,'GK':1,'DEF':2,'MID':3,'FWD':4,'BALL':5}


def process_clip(meta,contents,columns):
    import pyarrow.parquet as pq
    from opensportslib.datasets.utils.tracking import parse_frame,build_edge_index
    from gar_models.role_overlay import fill_frame
    path=Path(meta['original_path']);raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=meta['original_sha256']:raise ValueError('Original media does not match published reference SHA256')
    old=pq.ParquetFile(io.BytesIO(raw)).read(columns=columns,use_threads=False).to_pylist()
    table=pq.ParquetFile(io.BytesIO(contents)).read(columns=columns+['tracking_valid'],use_threads=False)
    if len(old)!=16 or len(table)!=meta['window_slots']:raise ValueError('Unexpected source frame shape')
    by_frame={}
    for i,frame in enumerate(table['frameNum'].to_pylist()):
        if frame is not None:by_frame.setdefault(frame,[]).append(i)
    anchors=[];ambiguous=0
    for frame in meta['sampled_frames']:
        matches=by_frame.get(frame,[])
        if len(matches)>1:ambiguous+=1
        anchors.append(matches[0] if len(matches)==1 else None)
    wanted=sorted({i for i in anchors if i is not None})
    dense=dict(zip(wanted,table.take(wanted).to_pylist()))
    changes=Counter();after=Counter(clips=1);issues=Counter();vectors=[]
    before_numeric=hashlib.sha256();after_numeric=hashlib.sha256()
    if ambiguous:issues['ambiguous_source_frame_numbers']=ambiguous
    for i,row in enumerate(old):
        original,pos0=parse_frame(row)
        source=dense.get(anchors[i]) if anchors[i] is not None else None
        enriched,counters,frame_issues=fill_frame(row,source,meta['sampled_frames'][i])
        updated,pos1=parse_frame(enriched)
        if not np.array_equal(original,updated,equal_nan=True):raise AssertionError('Numeric original features changed')
        before_numeric.update(original.tobytes());after_numeric.update(updated.tobytes())
        e0=build_edge_index(original,pos0,'positional');e1=build_edge_index(updated,pos1,'positional')
        pairs0={tuple(e) for e in e0.T.tolist()};pairs1={tuple(e) for e in e1.T.tolist()}
        if not pairs0.issubset(pairs1):raise AssertionError('Original graph edge removed')
        changes.update(counters);changes['added_directed_edges']+=len(pairs1-pairs0)
        changes['frames_with_added_edges']+=int(pairs1!=pairs0)
        issues.update(frame_issues);after.update(graph_counts(updated,pos1,e1))
        vectors.append([ROLE_CODES[p] for p in pos1])
    before=meta['baseline_counts']
    for key in ['clips','frames','valid_players','valid_nodes','padded_slots','valid_ball_frames','missing_ball_frames']:
        if after[key]!=before[key]:raise AssertionError('Original availability/shape differs from original graph audit')
    if before_numeric.hexdigest()!=after_numeric.hexdigest():raise AssertionError('Numeric hash differs')
    if after['players_missing_recognized_role']>before['players_missing_recognized_role']:raise AssertionError('Role coverage worsened')
    result=dict(id=meta['id'],game=meta['game'],label=meta['label'],complete=True,
                original_sha256=meta['original_sha256'],dense_member_sha256=hashlib.sha256(contents).hexdigest(),
                original_numeric_sha256=before_numeric.hexdigest(),candidate_numeric_sha256=after_numeric.hexdigest(),
                changes=dict(changes),issues=dict(issues),after=dict(after))
    return result,np.asarray(vectors,dtype=np.int8)


def audit_shard(job):
    shard,path,rows,output,columns=job
    output=Path(output);expected={r['member']:r for r in rows};seen=set();results=[];codes=[]
    target=output/shard.replace('.tar','.jsonl.gz');errors=[]
    with gzip.open(target,'wt',encoding='utf-8',compresslevel=1) as log,tarfile.open(path,'r|') as archive:
        for member in archive:
            if not member.name.endswith('.parquet'):continue
            if member.name not in expected:raise ValueError('Unexpected TRAIN tracking member: '+member.name)
            if member.name in seen:raise ValueError('Duplicate dense tracking member')
            seen.add(member.name);meta=expected[member.name]
            try:
                if not member.isfile() or not 0<member.size<=2*1024*1024:raise ValueError('Unsafe/unexpected TAR member')
                contents=archive.extractfile(member).read(member.size+1)
                if len(contents)!=member.size:raise ValueError('Incomplete TAR member')
                result,role_array=process_clip(meta,contents,columns)
                codes.append(role_array)
            except Exception as e:
                result=dict(id=meta['id'],game=meta['game'],label=meta['label'],complete=False,error=f'{type(e).__name__}: {e}')
                errors.append(result);codes.append(np.zeros((16,23),dtype=np.int8))
            results.append(result);log.write(json.dumps(result,separators=(',',':'))+'\n')
    if seen!=set(expected):raise ValueError('Missing dense members in verified shard')
    np.savez_compressed(output/shard.replace('.tar','.roles.npz'),
                        ids=np.asarray([r['id'] for r in results],dtype='S12'),roles=np.stack(codes),
                        complete=np.asarray([r['complete'] for r in results],dtype=bool))
    return dict(shard=shard,samples=len(results),errors=len(errors),audit=str(target),audit_sha256=sha(target),
                overlay=str(output/shard.replace('.tar','.roles.npz')),overlay_sha256=sha(output/shard.replace('.tar','.roles.npz')))


def main():
    import pyarrow.parquet as pq
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['plan','stage','output','osl-root']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();plan=json.loads(a.plan.read_text());stage=json.loads(a.stage.read_text())
    if stage['plan_sha256']!=sha(a.plan) or not stage['complete']:raise ValueError('Different/incomplete source stage')
    for relative,expected in plan['program_sha256'].items():
        if sha(ROOT/relative)!=expected:raise ValueError('Role audit program changed: '+relative)
    revision=subprocess.check_output(['git','-C',str(a.osl_root),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(a.osl_root),'status','--porcelain','--untracked-files=no'],text=True).strip()
    if revision!=plan['reference_revision'] or dirty:raise ValueError('Pinned reference changed')
    import opensportslib
    if not Path(opensportslib.__file__).resolve().is_relative_to(a.osl_root.resolve()):raise ValueError('Wrong reference import')
    if a.output.exists():raise ValueError('Never overwrite a role audit')
    if sha(Path(stage['routing']))!=stage['routing_sha256']:raise ValueError('Routing changed')
    if sha(Path(plan['baseline_graph_counts_path']))!=plan['baseline_graph_counts_sha256']:raise ValueError('Original graph evidence changed')
    baseline={}
    with Path(plan['baseline_graph_counts_path']).open() as f:
        for line in f:
            r=json.loads(line);baseline[r['id']]=r
    routes=pq.read_table(stage['routing']).to_pylist()
    if len(routes)!=plan['samples'] or {r['id'] for r in routes}!=set(baseline):raise ValueError('Different original ID coverage')
    groups={}
    for r in routes:
        old=baseline[r['id']]
        if old['game']!=r['game'] or old['label']!=r['label']:raise ValueError('Original game/class routing differs')
        r['baseline_counts']=old['counts'];groups.setdefault(r['shard'],[]).append(r)
    a.output.mkdir(parents=True);start=time.perf_counter()
    jobs=[]
    for shard,rows in sorted(groups.items()):
        key='train/shards/'+shard
        path=Path(stage['files'][key]);spec=next(s for s in plan['files'] if s['path']==key)
        if path.stat().st_size!=spec['bytes']:raise ValueError('Verified archive size changed')
        jobs.append((shard,str(path),rows,str(a.output),plan['original_columns']))
    summaries=[]
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for result in pool.map(audit_shard,jobs):
            summaries.append(result);print(json.dumps({'shard_completed':result['shard'],'samples':result['samples'],'errors':result['errors']}),flush=True)
    before_total=Counter();after_total=Counter();changes_total=Counter();issues_total=Counter()
    games={};classes={};errors=[];seen=set()
    for s in summaries:
        with gzip.open(s['audit'],'rt',encoding='utf-8') as f:
            for line in f:
                r=json.loads(line);sid=r['id']
                if sid in seen:raise ValueError('Duplicate output sample')
                seen.add(sid)
                if not r['complete']:errors.append(r);continue
                before=baseline[sid]['counts'];after=r['after'];changes=r['changes'];issues=r['issues']
                before_total.update(before);after_total.update(after);changes_total.update(changes);issues_total.update(issues)
                for container,key in [(games,r['game']),(classes,r['label'])]:
                    group=container.setdefault(key,dict(before=Counter(),after=Counter(),changes=Counter(),issues=Counter()))
                    group['before'].update(before);group['after'].update(after);group['changes'].update(changes);group['issues'].update(issues)
    if seen!=set(baseline):raise ValueError('Incomplete role output IDs')
    nonrole=changes_total['source_ball_nonrole_differences']+changes_total['source_player_nonrole_differences']
    ready=not errors and not issues_total and nonrole==0
    def summarize(group):return dict(before=add_rates(group['before']),after=add_rates(group['after']),changes=dict(group['changes']),issues=dict(group['issues']))
    report=dict(complete=not errors,ready_for_controlled_training=ready,technical_only=True,
                samples=len(seen),games=len(games),classes=len(classes),errors=errors,
                before=add_rates(before_total),after=add_rates(after_total),changes=dict(changes_total),blocking_issues=dict(issues_total),
                source_nonrole_differences_require_review=nonrole,
                by_game={k:summarize(v) for k,v in sorted(games.items())},by_class={k:summarize(v) for k,v in sorted(classes.items())},
                all_original_numeric_features_identical=not errors,all_original_graph_edges_retained=not errors,
                outputs=summaries,elapsed_seconds=time.perf_counter()-start,plan_sha256=sha(a.plan),stage_report_sha256=sha(a.stage),
                original_graph_counts_sha256=plan['baseline_graph_counts_sha256'],model_training=False,
                official_validation_used=False,official_test_used=False,
                limitations=['Graph coverage is not balanced accuracy or evidence of model improvement',
                             'Candidate is blocked if identity/role conflicts or additional source changes need review',
                             'Only original missing role fields may be filled; original observations stay fixed'])
    (a.output/'role-audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ['complete','ready_for_controlled_training','samples','games','classes','source_nonrole_differences_require_review','elapsed_seconds']}),flush=True)
    if errors:raise ValueError('Input failures; do not interpret incomplete counts as whole TRAIN')


if __name__=='__main__':main()
