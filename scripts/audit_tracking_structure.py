"""Audit all development clips for slot identity, missingness and time gaps."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
from pathlib import Path

from prepare_tracking_run import read_manifest, sha256


def observed(player: dict) -> bool:
    x, y = player.get('x'), player.get('y')
    return x is not None and y is not None and math.isfinite(float(x)) and math.isfinite(float(y))


def inspect_frames(frames: list[dict]) -> dict:
    counts = Counter({'clips': 1, 'frames': len(frames), 'slot_pairs': 0,
                      'identity_changes': 0, 'unknown_jerseys': 0,
                      'duplicate_jerseys': 0, 'nonfinite_coordinates': 0,
                      'nonpositive_observed_time_gaps': 0})
    teams = []
    for key in ('homePlayers', 'awayPlayers'):
        sequence = []
        for frame in frames:
            raw = frame.get(key)
            players = json.loads(raw) if raw and raw != 'null' else []
            known = []
            for player in players:
                try:
                    jersey = int(player['jerseyNum'])
                except (KeyError, ValueError, TypeError):
                    jersey = None
                    counts['unknown_jerseys'] += 1
                known.append((jersey, player))
            known.sort(key=lambda item: item[0] if item[0] is not None else 0)
            known = known[:11]
            jerseys = [j for j,p in known if j is not None]
            counts['duplicate_jerseys'] += len(jerseys)-len(set(jerseys))
            current = []
            for jersey, player in known:
                valid = observed(player)
                if player.get('x') is not None and player.get('y') is not None and not valid:
                    counts['nonfinite_coordinates'] += 1
                counts['observed_players'] += int(valid)
                current.append((jersey, valid))
            sequence.append(current)
        for previous,current in zip(sequence,sequence[1:]):
            for (old,old_valid),(new,new_valid) in zip(previous,current):
                if old_valid and new_valid and old is not None and new is not None:
                    counts['slot_pairs'] += 1
                    counts['identity_changes'] += int(old != new)
        teams.append(sequence)
    times, frame_gaps = Counter(), Counter()
    for i in range(1,len(frames)):
        before_valid = any(valid for team in teams for _,valid in team[i-1])
        after_valid = any(valid for team in teams for _,valid in team[i])
        if before_valid and after_valid:
            gap = float(frames[i]['videoTimeMs'])-float(frames[i-1]['videoTimeMs'])
            frame_gap = float(frames[i]['frameNum'])-float(frames[i-1]['frameNum'])
            if not math.isfinite(gap) or gap <= 0 or not math.isfinite(frame_gap) or frame_gap <= 0:
                counts['nonpositive_observed_time_gaps'] += 1
            times[f'{gap:g}'] += 1
            frame_gaps[f'{frame_gap:g}'] += 1
    counts['clips_with_identity_changes']=int(counts['identity_changes']>0)
    result={'counts':dict(counts),'observed_time_gaps_ms':dict(times),
            'observed_frame_gaps':dict(frame_gaps),'frame_counts':{str(len(frames)):1}}
    if counts['identity_changes']:
        entities=[('ball',0)]
        for name,team in zip(('home','away'),teams):
            entities.extend((name,j) for j in sorted({j for frame in team for j,_ in frame if j is not None}))
        indices=[]
        for t in range(len(frames)):
            source={('ball',0):0}
            for name,offset,team in zip(('home','away'),(1,12),teams):
                source.update({(name,j):offset+i for i,(j,_) in enumerate(team[t]) if j is not None})
            indices.append([source.get(entity,-1) for entity in entities])
        result['identity_alignment']={'entities':[f'{team}:{j}' for team,j in entities],
                                       'indices':indices}
    return result


def inspect_clip(job: tuple[str,str,str]) -> tuple[str,str,dict]:
    import pyarrow.parquet as pq
    split,sample_id,path = job
    try:
        frames = pq.ParquetFile(path).read(
            columns=['homePlayers','awayPlayers','videoTimeMs','frameNum'],use_threads=False).to_pylist()
        return split,sample_id,inspect_frames(frames)
    except Exception as exc:
        return split,sample_id,{'error':f'{type(exc).__name__}: {exc}'}


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.output.exists():
        raise ValueError('Refusing to overwrite an audit')
    if not 1 <= args.workers <= 8:
        raise ValueError('Use one to eight workers')
    jobs=[]; manifests={}; split_ids={}
    for split in ('train','valid'):
        manifest=args.data_root/split/f'{split}.json'
        ids,info=read_manifest(manifest)
        split_ids[split]=ids;manifests[split]=info
        for row in json.loads(manifest.read_text())['data']:
            inputs=[item for item in row['inputs'] if item['type']=='tracking_parquet']
            if len(inputs)!=1:
                raise ValueError('Expected exactly one tracking input')
            path=(manifest.parent/inputs[0]['path']).resolve()
            if not path.is_relative_to(manifest.parent.resolve()):
                raise ValueError('Media path leaves its split')
            jobs.append((split,row['id'],str(path)))
    if split_ids['train'] & split_ids['valid']:
        raise ValueError('Overlapping sample IDs')
    if set(manifests['train']['game_ids']) & set(manifests['valid']['game_ids']):
        raise ValueError('Overlapping games')
    counters={split:{key:Counter() for key in ['counts','observed_time_gaps_ms','observed_frame_gaps','frame_counts']}
              for split in ('train','valid')}
    errors=[];processed=0;alignments={split:{} for split in ('train','valid')}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save(complete):
        report={'complete':complete,'processed_clips':processed,'expected_clips':len(jobs),
                'splits':{s:{k:dict(v) for k,v in groups.items()} for s,groups in counters.items()},
                'manifests':manifests,'errors':errors,'identity_alignments':alignments,
                'script_sha256':sha256(Path(__file__)),
                'real_test_data_read':False}
        temporary=args.output.with_suffix('.partial.json')
        temporary.write_text(json.dumps(report,indent=2))
        temporary.replace(args.output)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as executor:
        for split,sample_id,result in executor.map(inspect_clip,jobs,chunksize=64):
            processed+=1
            if 'error' in result:
                errors.append({'split':split,'id':sample_id,'error':result['error']})
            else:
                alignment=result.pop('identity_alignment',None)
                if alignment is not None:alignments[split][sample_id]=alignment
                for key,value in result.items():counters[split][key].update(value)
            if processed%2000==0:
                save(False);print(f'Inspected {processed}/{len(jobs)} clips',flush=True)
    save(True)
    print(f'Complete: {processed} clips; {len(errors)} errors',flush=True)
    if errors:raise RuntimeError('Inspect the recorded audit errors')


if __name__=='__main__':
    main()
