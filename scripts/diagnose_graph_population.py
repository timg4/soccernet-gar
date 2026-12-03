"""Paired descriptive topology analysis from all immutable original TRAIN audit rows."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def describe(c):
    histogram={int(k.removeprefix('directed_edge_count_')):v for k,v in c.items() if k.startswith('directed_edge_count_')}
    assert sum(histogram.values())==c['frames']
    mean=sum(k*v for k,v in histogram.items())/c['frames']
    variance=sum(v*(k-mean)**2 for k,v in histogram.items())/c['frames']
    return dict(frames=c['frames'],valid_players=c['valid_players'],edges=c['directed_edges'],
                mean_edges_per_frame=mean,within_clip_edge_count_std=variance**.5,
                distinct_frame_edge_counts=len(histogram),
                player_neighbors_per_valid_player=(c['directed_player_player_edges']+c['directed_ball_player_edges']/2)/c['valid_players'] if c['valid_players'] else None,
                player_player_neighbors_per_valid_player=c['directed_player_player_edges']/c['valid_players'] if c['valid_players'] else None)


def main():
    out=ROOT/'runs/graph-diagnosis-20261030/population.json'
    if out.exists():raise ValueError('Never overwrite a diagnosis')
    audit_path=ROOT/'reports/GNN/role-audit-2026-10-28.json';audit=json.loads(audit_path.read_text())
    assert sha(audit_path)=='b9c67515135cb3ff4d227852b63c6cb82971689415ed971d903583cf46ce87a3'
    baseline_path=ROOT/'runs/gnn-graph-audit-20261028/per-clip.jsonl.gz';baseline={};digest=hashlib.sha256()
    with gzip.open(baseline_path,'rb') as f:
        for line in f:
            digest.update(line);r=json.loads(line);assert r['id'] not in baseline;baseline[r['id']]=r
    assert digest.hexdigest()==audit['original_graph_counts_sha256']
    records=[];seen=set();totals={v:Counter() for v in ['original','completed']}
    for spec in audit['outputs']:
        path=ROOT/'runs/gnn-role-audit-20261028'/Path(spec['audit']).name;assert sha(path)==spec['audit_sha256']
        with gzip.open(path,'rt') as f:
            for r in map(json.loads,f):
                assert r['id'] not in seen and r['complete'] and not r['issues'];seen.add(r['id']);old=baseline[r['id']]
                before=old['counts'];after=r['after'];a,b=describe(before),describe(after)
                totals['original'].update(before);totals['completed'].update(after)
                records.append(dict(id=r['id'],game=r['game'],label=r['label'],original=a,completed=b))
    assert len(seen)==62159 and seen==set(baseline)
    for v,key in [('original','before'),('completed','after')]:
        assert dict(totals[v])=={k:val for k,val in audit[key].items() if k!='rates'}
    by_class={}
    for cls in sorted({r['label'] for r in records}):
        rows=[r for r in records if r['label']==cls];by_class[cls]=dict(samples=len(rows))
        for v in totals:
            cs=audit['by_class'][cls]['before' if v=='original' else 'after']
            by_class[cls][v]=dict(mean_edges_per_frame=cs['directed_edges']/cs['frames'],
                mean_player_neighbors=(cs['directed_player_player_edges']+cs['directed_ball_player_edges']/2)/cs['valid_players'],
                clips_with_constant_edge_count=sum(r[v]['distinct_frame_edge_counts']==1 for r in rows),
                mean_within_clip_edge_count_std=sum(r[v]['within_clip_edge_count_std'] for r in rows)/len(rows))
    report=dict(complete=True,scope='All62159 original official TRAIN audit rows; descriptive topology, no fitted classifier',
                samples=62159,games=len({r['game'] for r in records}),classes=10,
                totals={v:describe(c) for v,c in totals.items()},by_class=by_class,
                constant_edge_count_clips={v:sum(r[v]['distinct_frame_edge_counts']==1 for r in records) for v in totals},
                mean_within_clip_edge_count_std={v:sum(r[v]['within_clip_edge_count_std'] for r in records)/len(records) for v in totals},
                topology_variance_note='Constant edge COUNT does not establish identical edge endpoints or absence of motion.',
                role_audit_sha256=sha(audit_path),script_sha256=sha(Path(__file__)),
                no_training=True,official_validation_used=False,official_test_used=False)
    out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    with gzip.open(out.with_name('population-by-clip.jsonl.gz'),'wt',encoding='utf-8') as f:
        for r in records:f.write(json.dumps(r,separators=(',',':'))+'\n')
    print(json.dumps({k:report[k] for k in ['samples','totals','constant_edge_count_clips','mean_within_clip_edge_count_std']},indent=2))


if __name__=='__main__':main()
