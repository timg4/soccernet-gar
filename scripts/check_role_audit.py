"""Independently verify role tables, TRAIN identities, feature hashes and counts."""
from collections import Counter
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def lines(path):
    return gzip.open(path,'rb') if path.suffix=='.gz' else path.open('rb')


def check_rates(c,r):
    assert dict(c)=={k:v for k,v in r.items() if k!='rates'}
    ratios={'player_roles_missing':('players_missing_recognized_role','valid_players'),
            'frames_without_direct_player_edges':('frames_without_player_player_edges','frames_with_players'),
            'player_observations_isolated':('isolated_valid_players','valid_players'),
            'isolated_with_ball':('isolated_valid_players_ball_present','ball_present_player_observations'),
            'isolated_without_ball':('isolated_valid_players_ball_missing','ball_missing_player_observations'),
            'padded_slots_in_fixed_readout':('padded_slots','fixed_slots'),
            'opponent_pairs_reachable_within_two_hops':('directed_opponent_pairs_reachable_within_two_hops','directed_opponent_pairs')}
    for key,(num,den) in ratios.items():
        expected=c[num]/c[den] if c[den] else None
        assert (expected is None and r['rates'][key] is None) or abs(expected-r['rates'][key])<1e-14


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['report','directory','baseline-counts','manifest','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=json.loads(a.report.read_text());assert r['complete'] and r['technical_only']
    source=json.loads(a.manifest.read_text());assert source['hf_split']=='train'
    expected={v['id']:(str(v['metadata']['game_id']),v['labels']['action']['label']) for v in source['data']}
    baseline={};h=hashlib.sha256()
    with lines(a.baseline_counts) as f:
        for line in f:
            h.update(line);row=json.loads(line);assert row['id'] not in baseline;baseline[row['id']]=row['counts']
    assert h.hexdigest()==r['original_graph_counts_sha256'] and set(baseline)==set(expected)
    seen=set();total={'before':Counter(),'after':Counter(),'changes':Counter(),'issues':Counter()};games={};classes={};table_ids=set()
    for output in r['outputs']:
        audit=a.directory/Path(output['audit']).name;overlay=a.directory/Path(output['overlay']).name
        assert sha(audit)==output['audit_sha256'] and sha(overlay)==output['overlay_sha256']
        with np.load(overlay,allow_pickle=False) as z:
            ids=[v.decode('ascii') for v in z['ids']];codes=z['roles'];complete=z['complete']
            assert len(ids)==len(set(ids))==output['samples'] and codes.shape==(len(ids),16,23)
            assert codes.dtype==np.int8 and np.all(complete) and not table_ids.intersection(ids)
            assert np.isin(codes[:,:,0],[0,5]).all() and ((codes[:,:,1:]>=0)&(codes[:,:,1:]<=4)).all()
            table_ids.update(ids);index={sid:i for i,sid in enumerate(ids)};shard_seen=set()
            with gzip.open(audit,'rt',encoding='utf-8') as f:
                for line in f:
                    row=json.loads(line);sid=row['id'];assert row['complete'] and sid not in seen
                    assert expected[sid]==(row['game'],row['label']) and sid in index
                    seen.add(sid);shard_seen.add(sid);c=row['after'];before=baseline[sid];changes=row['changes']
                    assert row['original_numeric_sha256']==row['candidate_numeric_sha256']
                    vector=codes[index[sid]]
                    assert int((vector[:,1:]>0).sum())==c['players_with_recognized_role']
                    assert int((vector[:,0]==5).sum())==c['valid_ball_frames']
                    assert c['frames']==16 and c['fixed_slots']==368
                    assert c['valid_nodes']+c['padded_slots']==368
                    assert c['valid_players']-c['players_with_recognized_role']==c['players_missing_recognized_role']
                    for key in ['valid_players','valid_nodes','padded_slots','valid_ball_frames','missing_ball_frames']:
                        assert c[key]==before[key]
                    assert c['players_with_recognized_role']==before['players_with_recognized_role']+changes.get('filled_player_roles',0)
                    assert c['directed_edges']==before['directed_edges']+changes.get('added_directed_edges',0)
                    for group in [total,games.setdefault(row['game'],{k:Counter() for k in total}),classes.setdefault(row['label'],{k:Counter() for k in total})]:
                        group['before'].update(before);group['after'].update(c);group['changes'].update(changes);group['issues'].update(row['issues'])
            assert shard_seen==set(ids)
    assert seen==table_ids==set(expected) and len(seen)==62159 and len(games)==45 and len(classes)==10
    for key in ['before','after']:check_rates(total[key],r[key])
    assert dict(total['changes'])==r['changes'] and dict(total['issues'])==r['blocking_issues']
    for groups,reported in [(games,r['by_game']),(classes,r['by_class'])]:
        assert set(groups)==set(reported)
        for key,g in groups.items():
            for side in ['before','after']:check_rates(g[side],reported[key][side])
            for side in ['changes','issues']:assert dict(g[side])==reported[key][side]
    proof=dict(passed=True,ids_verified=len(seen),games_verified=len(games),classes_verified=len(classes),
               source_roles_tables_verified=len(r['outputs']),all_role_table_counts_consistent=True,
               all_per_clip_numeric_fingerprints_equal=True,all_group_counts_and_rates_recomputed=True,
               ready_for_controlled_training=r['ready_for_controlled_training'],role_audit_sha256=sha(a.report),
               verifier_sha256=sha(__file__),model_performance_evidence=False,
               limitation='Feature hashes are checked against each other; raw numeric equality was executed natively by the pinned parser')
    a.output.write_text(json.dumps(proof,indent=2),encoding='utf-8',newline='\n');print(json.dumps(proof))


if __name__=='__main__':main()
