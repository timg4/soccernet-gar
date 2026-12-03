"""Technical graph-construction probe at the same sixteen TRAIN timestamps."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pyarrow.parquet as pq

COLS = ['videoTimeMs', 'frameNum', 'period', 'balls', 'homePlayers', 'awayPlayers']
OSL_REVISION = 'b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68'


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def graph_stats(features, positions, builder):
    edges = builder(features, positions, 'positional')
    pairs = {tuple(e) for e in edges.T.tolist()}
    return dict(directed_edges=len(pairs), role_tagged_players=sum(bool(p) for p in positions[1:]),
                player_player_edges=sum(a != 0 and b != 0 for a,b in pairs),
                ball_edges=sum(a == 0 or b == 0 for a,b in pairs)), pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--osl-root', type=Path, required=True)
    a = p.parse_args()
    import opensportslib
    from opensportslib.datasets.utils.tracking import parse_frame, build_edge_index
    if not Path(opensportslib.__file__).resolve().is_relative_to(a.osl_root.resolve()):
        raise ValueError('Unexpected reference implementation import')
    rev = subprocess.check_output(['git','-C',str(a.osl_root),'rev-parse','HEAD'],text=True).strip()
    dirty = subprocess.check_output(['git','-C',str(a.osl_root),'status','--porcelain'],text=True).strip()
    if rev != OSL_REVISION or dirty:
        raise ValueError('Pinned reference source changed')
    retrieval = json.loads((a.directory/'retrieval.json').read_text())
    if retrieval['sample_id'] != 'train_025108' or retrieval['source_split'] != 'train':
        raise ValueError('Only the fixed known TRAIN clip is allowed')
    for name in ('sampled','dense'):
        if digest(a.directory/f'{name}.parquet') != retrieval[f'{name}_sha256']:
            raise ValueError('Source bytes changed')
    old = pq.read_table(a.directory/'sampled.parquet',columns=COLS).to_pylist()
    dense = pq.read_table(a.directory/'dense.parquet',columns=COLS).to_pylist()
    if len(old) != 16 or len(dense) != 144:
        raise ValueError('Unexpected source shape')
    rows=[]
    for i,r in enumerate(old):
        s=dense[i*9]
        if any(r[k] != s[k] for k in COLS[:3]):
            raise ValueError('Anchor timestamps differ')
        x0,p0=parse_frame(r)
        x1,p1=parse_frame(s)
        if not np.array_equal(x0,x1,equal_nan=True):
            raise ValueError('Numeric node features differ before graph construction')
        g0,e0=graph_stats(x0,p0,build_edge_index)
        g1,e1=graph_stats(x1,p1,build_edge_index)
        # Switch only the role list; preserve original numeric inputs exactly.
        swapped=build_edge_index(x0,p1,'positional')
        if {tuple(e) for e in swapped.T.tolist()} != e1:
            raise ValueError('Role-only change does not reproduce enriched graph')
        if not e0.issubset(e1):
            raise ValueError('Unexpected loss of original graph edges')
        rows.append(dict(anchor_index=i,dense_index=i*9,time_ms=r['videoTimeMs'],
                         numeric_node_features_identical=True,original=g0,enriched=g1,
                         added_directed_edges=len(e1-e0),removed_directed_edges=len(e0-e1),
                         enriched_graph_reproduced_by_swapping_only_roles=True))
    report=dict(sample_id=retrieval['sample_id'],source_split='train',
                method='Unchanged pinned parse_frame and positional edge builder; same 16 timestamps and numeric node features; role-list-only intervention',
                reference_revision=rev,reference_source_clean=True,
                reference_tracking_module_sha256=digest(a.osl_root/'opensportslib/datasets/utils/tracking.py'),
                script_sha256=digest(__file__),retrieval_sha256=digest(a.directory/'retrieval.json'),
                all_numeric_node_features_identical=True,all_role_only_graph_replays_exact=True,
                frames_with_changed_edges=sum(r['added_directed_edges']>0 for r in rows),
                original_frames_without_any_edges=sum(r['original']['directed_edges']==0 for r in rows),
                original_frames_without_player_player_edges=sum(r['original']['player_player_edges']==0 for r in rows),
                enriched_frames_without_player_player_edges=sum(r['enriched']['player_player_edges']==0 for r in rows),
                anchors=rows,training=False,model_predictions_computed=False,performance_evidence=False,
                official_validation_used=False,official_test_used=False,
                limitations=['One previously viewed TRAIN clip; no estimate of prevalence or performance',
                             'More graph edges need not improve balanced accuracy',
                             'No change to frozen R01 or upstream reference code'])
    (a.directory/'role-graph-check.json').write_text(json.dumps(report,indent=2),encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in report.items() if k!='anchors'},indent=2))
    print('edge_counts',[(r['anchor_index'],r['original']['directed_edges'],r['enriched']['directed_edges']) for r in rows])


if __name__ == '__main__':
    main()
