"""Read quality fields from official train only; never train or read event columns."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
import multiprocessing
from pathlib import Path

from prepare_tracking_run import read_manifest, sha256


def records(value):
    if value is None or value == '' or value == 'null':
        return []
    result = json.loads(value) if isinstance(value, str) else value
    if not isinstance(result, list):
        raise ValueError('Expected an object array')
    return result


def status(obj):
    if obj is None:
        return 'MISSING'
    x, y = obj.get('x'), obj.get('y')
    if x is None or y is None or not all(math.isfinite(float(v)) for v in (x,y)):
        return 'MISSING'
    flag = str(obj.get('visibility') or 'UNKNOWN').upper()
    return flag if flag in ('VISIBLE', 'ESTIMATED') else 'UNKNOWN'


def inspect_quality(frames):
    if len(frames) != 16:
        raise ValueError('This fixed analysis requires sixteen frames')
    ball, players, confidence = Counter(), Counter(), Counter()
    trace, player_visible_trace, no_visible = [], [], 0
    negative_z = 0
    for frame in frames:
        balls = records(frame.get('balls'))
        b = balls[0] if balls else None  # same first-ball convention as reference
        ball_status = status(b)
        ball[ball_status] += 1
        trace.append({'VISIBLE':'V','ESTIMATED':'E','UNKNOWN':'U','MISSING':'M'}[ball_status])
        if ball_status != 'MISSING' and b.get('z') is not None:
            z = float(b['z'])
            negative_z += int(math.isfinite(z) and z < 0)
        frame_players = Counter()
        for name in ('homePlayers', 'awayPlayers'):
            team = sorted(records(frame.get(name)), key=lambda p: int(p.get('jerseyNum',0)))[:11]
            frame_players['MISSING'] += 11-len(team)
            confidence['MISSING_COORDINATE'] += 11-len(team)
            for obj in team:
                flag = status(obj)
                frame_players[flag] += 1
                conf = str(obj.get('confidence') or 'UNKNOWN').upper()
                confidence['MISSING_COORDINATE' if flag == 'MISSING' else conf if conf in ('LOW','MEDIUM','HIGH') else 'UNKNOWN'] += 1
        players.update(frame_players)
        player_visible_trace.append(frame_players['VISIBLE'])
        no_visible += int(frame_players['VISIBLE']==0 and ball_status!='VISIBLE'
                          and frame_players['ESTIMATED']+int(ball_status=='ESTIMATED')>0
                          and frame_players['UNKNOWN']==0 and ball_status!='UNKNOWN')
    result = {'ball_'+k.lower(): ball[k] for k in ('VISIBLE','ESTIMATED','MISSING','UNKNOWN')}
    result.update({'player_'+k.lower(): players[k] for k in ('VISIBLE','ESTIMATED','MISSING','UNKNOWN')})
    result.update(ball_trace=''.join(trace), player_visible_trace=player_visible_trace,
                  player_confidence=dict(confidence), all_available_estimated_frames=no_visible,
                  negative_ball_height_frames=negative_z, event_sample_ball_status=trace[8])
    assert sum(result['ball_'+k] for k in ('visible','estimated','missing','unknown')) == 16
    assert sum(result['player_'+k] for k in ('visible','estimated','missing','unknown')) == 352
    return result


def inspect_file(job):
    import pyarrow.parquet as pq
    sid, path = job
    try:
        rows = pq.ParquetFile(path).read(columns=['balls','homePlayers','awayPlayers'],use_threads=False).to_pylist()
        return sid, inspect_quality(rows), None
    except Exception as exc:
        return sid, None, f'{type(exc).__name__}: {exc}'


def audit(manifest, plan_path, output, workers):
    if output.exists() and any(output.iterdir()):
        raise ValueError('Audit output must be new or empty')
    plan = json.loads(plan_path.read_text())
    if sha256(manifest) != plan['train_manifest_sha256'] or sha256(Path(__file__)) != plan['script_sha256']['audit_tracking_quality.py']:
        raise ValueError('Frozen source or audit implementation changed')
    document = json.loads(manifest.read_text())
    if document.get('hf_split') != 'train':
        raise ValueError('Only official train may be audited')
    ids, source = read_manifest(manifest)
    annotations = {r['id']:r for r in document['data']}
    jobs=[]
    for sid, row in annotations.items():
        inputs = [i for i in row['inputs'] if i['type']=='tracking_parquet']
        if len(inputs)!=1:
            raise ValueError('Expected one raw tracking input')
        path=(manifest.parent/inputs[0]['path']).resolve()
        if not path.is_relative_to(manifest.parent.resolve()):
            raise ValueError('Tracking path leaves official train')
        jobs.append((sid,str(path)))
    output.mkdir(parents=True,exist_ok=True)
    target=output/'quality-by-clip.jsonl.gz'; temporary=output/'quality-by-clip.partial.jsonl.gz'
    errors=[]; completed=0
    hist={key:Counter() for key in ['ball_visible','ball_estimated','ball_missing','ball_unknown',
                                  'player_visible','player_estimated','player_missing','player_unknown',
                                  'all_available_estimated_frames','event_sample_ball_status']}
    with gzip.open(temporary,'wt',encoding='utf-8',compresslevel=3) as stream:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            for sid, quality, error in pool.map(inspect_file,jobs,chunksize=64):
                completed+=1
                if error:
                    errors.append({'id':sid,'error':error})
                else:
                    annotation=annotations[sid]
                    row=dict(id=sid,game_id=str(annotation['metadata']['game_id']),
                             label=annotation['labels']['action']['label'],**quality)
                    stream.write(json.dumps(row,separators=(',',':'))+'\n')
                    for key in hist:hist[key][str(row[key])]+=1
                if completed%2000==0:
                    (output/'progress.json').write_text(json.dumps({'processed':completed,'expected':len(ids),'errors':len(errors)}))
                    print(f'Quality inspected {completed}/{len(ids)}',flush=True)
    temporary.replace(target)
    report={'complete':not errors and completed==len(ids),'processed_clips':completed,
            'expected_clips':len(ids),'errors':errors,'source':source,'quality_file':str(target),
            'quality_file_sha256':sha256(target),'histograms':{k:dict(v) for k,v in hist.items()},
            'plan_sha256':sha256(plan_path),'script_sha256':sha256(Path(__file__)),
            'columns_read':['balls','homePlayers','awayPlayers'],
            'official_validation_used':False,'official_test_used':False,'training_performed':False}
    (output/'quality-audit.json').write_text(json.dumps(report,indent=2))
    if not report['complete']:
        raise RuntimeError('Incomplete quality audit; inspect errors')
    print(f'Completed quality audit: {completed} clips',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4,choices=range(1,9))
    a=p.parse_args();audit(a.manifest.resolve(),a.plan.resolve(),a.output_dir.resolve(),a.workers)
