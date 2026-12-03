"""Describe the original GNN's actual TRAIN input graphs, using pinned code."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import subprocess
import time

import numpy as np

ROLES={'GK','DEF','MID','FWD'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def graph_counts(features,positions,edges,missing=-200.0):
    """Pure graph measurements; padding is excluded from valid-node topology."""
    if features.shape!=(23,8) or edges.ndim!=2 or edges.shape[0]!=2 or len(positions)!=23:
        raise ValueError('Unexpected native graph shape')
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite reference features')
    valid=features[:,0]!=missing
    player=valid.copy();player[0]=False
    home=player & (features[:,3]==1)
    away=player & (features[:,4]==1)
    n=int(player.sum());ball=bool(valid[0])
    if int(home.sum()+away.sum())!=n:
        raise ValueError('Unexpected player type flags')
    if edges.size and (edges.min()<0 or edges.max()>22 or not valid[edges].all()):
        raise ValueError('Edge references a missing/out-of-range node')
    src,dst=edges
    pp=(src!=0)&(dst!=0)
    pp_edges=int(pp.sum())
    cross=int(((home[src]&away[dst])|(away[src]&home[dst])).sum())
    # These are properties of the audited positional builder, not GNNs in general.
    if cross:
        raise ValueError('Unexpected direct cross-team edge in positional strategy')
    ball_edges=int(((src==0)|(dst==0)).sum())
    if ball_edges!=(2*n if ball else 0):
        raise ValueError('Unexpected ball-star topology')
    degrees=np.bincount(src,minlength=23)
    pp_degrees=np.bincount(src[pp],minlength=23)
    known=np.array([p in ROLES for p in positions],dtype=bool)&player
    unknown_nonempty=sum(bool(positions[i]) and positions[i] not in ROLES for i in np.flatnonzero(player))
    neighbors=[0]*23
    for a,b in edges.T:
        neighbors[int(a)]|=1<<int(b)
        neighbors[int(b)]|=1<<int(a)
    remaining=sum(1<<int(i) for i in np.flatnonzero(valid));components=0
    while remaining:
        components+=1;frontier=remaining & -remaining
        while frontier:
            bit=frontier & -frontier;frontier^=bit
            if not remaining & bit:continue
            remaining^=bit;i=bit.bit_length()-1
            frontier|=neighbors[i]&remaining
    opposing_pairs=2*int(home.sum())*int(away.sum())
    c=Counter(frames=1,frames_with_players=int(n>0),frames_with_any_valid_node=int(valid.any()),
              valid_players=n,players_with_recognized_role=int(known.sum()),
              players_missing_recognized_role=n-int(known.sum()),players_with_unknown_nonempty_role=unknown_nonempty,
              valid_ball_frames=int(ball),missing_ball_frames=int(not ball),
              ball_present_player_observations=n if ball else 0,
              ball_missing_player_observations=n if not ball else 0,
              fixed_slots=23,valid_nodes=int(valid.sum()),padded_slots=23-int(valid.sum()),
              directed_edges=int(edges.shape[1]),directed_player_player_edges=pp_edges,
              directed_ball_player_edges=ball_edges,directed_opponent_edges=cross,
              frames_without_player_player_edges=int(n>0 and pp_edges==0),
              valid_players_without_player_neighbor=int((player & (pp_degrees==0)).sum()),
              isolated_valid_players=int((player & (degrees==0)).sum()),
              isolated_valid_players_ball_present=int((player & (degrees==0)).sum()) if ball else 0,
              isolated_valid_players_ball_missing=int((player & (degrees==0)).sum()) if not ball else 0,
              directed_opponent_pairs=opposing_pairs,
              directed_opponent_pairs_reachable_within_two_hops=opposing_pairs if ball else 0)
    c[f'component_count_{components}']=1
    c[f'valid_player_count_{n}']=1
    c[f'directed_edge_count_{edges.shape[1]}']=1
    return c


def inspect(job):
    import pyarrow.parquet as pq
    from opensportslib.datasets.utils.tracking import parse_frame,build_edge_index,MISSING_VALUE
    sid,game,label,path=job
    try:
        rows=pq.ParquetFile(path).read(columns=['balls','homePlayers','awayPlayers'],use_threads=False).to_pylist()
        if len(rows)!=16:raise ValueError('Expected original sixteen-frame input')
        total=Counter(clips=1)
        for row in rows:
            x,p=parse_frame(row)
            total.update(graph_counts(x,p,build_edge_index(x,p,'positional'),MISSING_VALUE))
        return sid,game,label,dict(total),None
    except Exception as e:
        return sid,game,label,None,f'{type(e).__name__}: {e}'


def add_rates(counts):
    d=dict(sorted(counts.items()))
    def rate(a,b):return counts[a]/counts[b] if counts[b] else None
    d['rates']=dict(player_roles_missing=rate('players_missing_recognized_role','valid_players'),
                   frames_without_direct_player_edges=rate('frames_without_player_player_edges','frames_with_players'),
                   player_observations_isolated=rate('isolated_valid_players','valid_players'),
                   isolated_with_ball=rate('isolated_valid_players_ball_present','ball_present_player_observations'),
                   isolated_without_ball=rate('isolated_valid_players_ball_missing','ball_missing_player_observations'),
                   padded_slots_in_fixed_readout=rate('padded_slots','fixed_slots'),
                   opponent_pairs_reachable_within_two_hops=rate('directed_opponent_pairs_reachable_within_two_hops','directed_opponent_pairs'))
    return d


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['plan','manifest','osl-root','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--technical-probe',action='store_true',help='Only the three already viewed clips; runtime/correctness check, not full audit')
    a=p.parse_args();plan=json.loads(a.plan.read_text())
    if digest(__file__)!=plan['script_sha256']:
        raise ValueError('Audit program differs from the fixed diagnostic plan')
    if digest(a.manifest)!=plan['source_manifest_sha256']:
        raise ValueError('Wrong frozen training manifest')
    revision=subprocess.check_output(['git','-C',str(a.osl_root),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(a.osl_root),'status','--porcelain','--untracked-files=no'],text=True).strip()
    if revision!=plan['reference_revision'] or dirty:raise ValueError('Reference source changed')
    import opensportslib
    if not Path(opensportslib.__file__).resolve().is_relative_to(a.osl_root.resolve()):
        raise ValueError('Wrong reference import')
    source=json.loads(a.manifest.read_text())
    if source.get('hf_split')!='train':raise ValueError('Only official TRAIN allowed')
    if a.output.exists():raise ValueError('Never overwrite an audit')
    jobs=[]
    for row in source['data']:
        if a.technical_probe and row['id'] not in {'train_025108','train_006878','train_018684'}:continue
        inputs=[x for x in row['inputs'] if x['type']=='tracking_parquet']
        if len(inputs)!=1:raise ValueError('Ambiguous tracking input')
        path=(a.manifest.parent/inputs[0]['path']).resolve()
        if not path.is_relative_to(a.manifest.parent.resolve()):raise ValueError('Input escapes TRAIN root')
        jobs.append((row['id'],str(row['metadata']['game_id']),row['labels']['action']['label'],str(path)))
    if len(jobs)!=(3 if a.technical_probe else 62159):raise ValueError('Incomplete fixed scope')
    a.output.mkdir(parents=True)
    start=time.perf_counter();total=Counter();games={};classes={};errors=[];ids=[]
    if a.technical_probe:results=map(inspect,jobs);pool=None
    else:
        pool=ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'))
        results=pool.map(inspect,jobs,chunksize=32)
    try:
        with (a.output/'per-clip.jsonl').open('x',encoding='utf-8') as f:
            for sid,game,label,counts,error in results:
                ids.append(sid)
                if error:errors.append(dict(id=sid,error=error));continue
                total.update(counts);games.setdefault(game,Counter()).update(counts);classes.setdefault(label,Counter()).update(counts)
                f.write(json.dumps(dict(id=sid,game=game,label=label,counts=counts),separators=(',',':'))+'\n')
                if len(ids)%10000==0:print(json.dumps({'processed':len(ids),'errors':len(errors)}),flush=True)
    finally:
        if pool:pool.shutdown()
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate clip IDs')
    if not a.technical_probe and not errors:
        expected_classes=set(source['labels']['action']['labels'])
        if len(games)!=45 or set(classes)!=expected_classes:
            raise ValueError('Incomplete game/class coverage')
    tracking=a.osl_root/'opensportslib/datasets/utils/tracking.py'
    backbone=a.osl_root/'opensportslib/models/backbones/builder.py'
    report=dict(complete=not errors,scope='known-clip technical probe' if a.technical_probe else 'entire official TRAIN',
                samples=len(jobs),games=len(games),classes=len(classes),read_errors=errors,
                total=add_rates(total),by_game={k:add_rates(v) for k,v in sorted(games.items())},
                by_class={k:add_rates(v) for k,v in sorted(classes.items())},
                elapsed_seconds=time.perf_counter()-start,workers=1 if a.technical_probe else a.workers,
                manifest_sha256=digest(a.manifest),plan_sha256=digest(a.plan),script_sha256=digest(__file__),
                reference_revision=revision,reference_tracking_sha256=digest(tracking),reference_backbone_sha256=digest(backbone),
                per_clip_sha256=digest(a.output/'per-clip.jsonl'),ids_sha256=hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest(),
                model_training=False,weights_or_predictions_read=False,official_validation_used=False,official_test_used=False,
                interpretation=['Topology/availability descriptions, not balanced accuracy or causal evidence',
                                'Zero direct player-player edges can still allow two-hop exchange through ball',
                                'Readout padding count describes fixed slots, not their learned contribution'])
    (a.output/'graph-audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ['complete','scope','samples','games','classes','elapsed_seconds']}),flush=True)
    print(json.dumps(report['total']['rates']),flush=True)
    if errors:raise ValueError('Audit has input failures; do not interpret partial totals as complete')


if __name__=='__main__':
    main()
