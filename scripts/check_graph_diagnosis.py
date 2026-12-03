"""Independent Torch/Gram/pair-distance verification of saved representation metrics."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];WORK=ROOT/'runs/graph-diagnosis-20261030'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    torch.set_num_threads(1)
    plan=json.loads((ROOT/'reports/GNN/DIAGNOSE_2026-10-30/plan.json').read_text())
    for name,expected in plan['implementation_sha256'].items():assert sha(ROOT/name)==expected
    folder=WORK/'case-study';report=json.loads((folder/'report.json').read_text())
    assert report['complete'] and report['case_id']=='train_025108' and report['fold']==1
    assert report['original_raw_feature_hash_matches_native_audit'] and report['features_equal_between_topologies'] and report['all_native_probe_edge_counts_equal']
    assert sha(folder/'representations.npz')==report['representation_snapshot_sha256']
    assert sha(folder/'layer-metrics.jsonl.gz')==report['metrics_sha256']
    assert sha(folder/'aggregation-norms.npz')==report['aggregation_norms_sha256']
    for name,expected in report['source_sha256'].items():assert sha(WORK/'source'/name)==expected
    for check in report['native_weight_replays']:
        source=ROOT/f'runs/g02-results-20261029/fold-1-{check["variant"]}'
        result=json.loads((source/'result.json').read_text());assert sha(source/'selected-checkpoint.pt')==result['checkpoint_sha256']==check['checkpoint_sha256']
        assert check['replay_label_exact'] and check['max_confidence_difference']<=1e-5 and check['strict_load'] and check['parameters']==180510
    assert all(o['dense_formula_max_error']<=1e-8 for o in report['outputs'])
    with np.load(folder/'representations.npz',allow_pickle=False) as a:snapshots={k:a[k] for k in a.files}
    assert len(snapshots)==4 and all(v.shape==(21,16,23,64) for v in snapshots.values())
    indices={'home':list(range(1,12)),'away':list(range(12,23)),'all_players':list(range(1,23))}
    rows=[]
    with gzip.open(folder/'layer-metrics.jsonl.gz','rt',encoding='utf-8') as f:rows=list(map(json.loads,f))
    assert len(rows)==4032
    maximum=0.
    for r in rows:
        x=torch.tensor(snapshots[r['weights']+'__'+r['topology']][r['layer'],r['frame'],indices[r['group']]],dtype=torch.float64)
        count=len(x);norm=x.norm(dim=1)
        pairs=torch.triu_indices(count,count,offset=1)
        differences=x[pairs[0]]-x[pairs[1]]
        variance=float(differences.square().sum()/count**2)
        # Ordered-pair identity: sum_{i<j}||xi-xj||²/n² is mean centered squared norm.
        cosine=float(((x[pairs[0]]*x[pairs[1]]).sum(1)/(norm[pairs[0]]*norm[pairs[1]])).mean())
        centered=x-x.mean(0)
        def rank(z):
            gram=z.T@z;trace=float(torch.trace(gram));return trace**2/float(gram.square().sum()) if trace else 0.
        values=dict(mean_l2_norm=float(norm.mean()),mean_pair_cosine=cosine,centered_variance=variance,
                    centered_variance_fraction=variance/float(x.square().sum()/count),participation_rank=rank(x),centered_participation_rank=rank(centered))
        assert r['stats']['nodes']==count
        for key,value in values.items():
            difference=abs(value-r['stats'][key]);maximum=max(maximum,difference)
            assert np.isclose(value,r['stats'][key],atol=1e-9,rtol=1e-9),(key,value,r['stats'][key])
    assert np.array_equal(snapshots['original__original'][0],snapshots['original__completed'][0])
    assert np.array_equal(snapshots['completed__original'][0],snapshots['completed__completed'][0])
    population=json.loads((WORK/'population.json').read_text());assert population['samples']==62159 and population['games']==45 and population['classes']==10
    import math
    sums={v:dict(edges=0,frames=0,valid_players=0,constant=0,within_std=[]) for v in ['original','completed']};seen=set()
    with gzip.open(WORK/'population-by-clip.jsonl.gz','rt',encoding='utf-8') as f:
        for row in map(json.loads,f):
            assert row['id'] not in seen;seen.add(row['id'])
            for v in sums:
                d=row[v];q=sums[v];q['edges']+=d['edges'];q['frames']+=d['frames'];q['valid_players']+=d['valid_players']
                q['constant']+=int(d['distinct_frame_edge_counts']==1);q['within_std'].append(d['within_clip_edge_count_std'])
    assert len(seen)==62159
    for v,q in sums.items():
        assert q['edges']==population['totals'][v]['edges'] and q['frames']==population['totals'][v]['frames'] and q['valid_players']==population['totals'][v]['valid_players']
        assert q['constant']==population['constant_edge_count_clips'][v]
        assert abs(math.fsum(q['within_std'])/62159-population['mean_within_clip_edge_count_std'][v])<1e-12
    endpoints=json.loads((WORK/'completed-topologies.json').read_text())
    endpoint_plan=json.loads((ROOT/'reports/GNN/DIAGNOSE_2026-10-30/exploratory-endpoints-plan.json').read_text())
    assert endpoints['passed'] and endpoints['script_sha256']==endpoint_plan['code_sha256']==sha(ROOT/'scripts/check_completed_topologies.py')
    assert endpoints['verified_edges']==population['totals']['completed']['edges']
    endpoint_ids=set();constant=0;equal_counts=0
    with gzip.open(WORK/'completed-topologies-by-clip.jsonl.gz','rt',encoding='utf-8') as f:
        for row in map(json.loads,f):
            assert row['id'] not in endpoint_ids and 1<=row['distinct_edge_counts']<=row['distinct_endpoint_topologies']<=16
            endpoint_ids.add(row['id']);constant+=int(row['distinct_endpoint_topologies']==1);equal_counts+=int(row['distinct_edge_counts']==1)
    assert endpoint_ids==seen and constant==endpoints['constant_completed_endpoint_topology_clips']
    assert equal_counts==population['constant_edge_count_clips']['completed']
    assert sum(v['samples'] for v in endpoints['by_class'].values())==62159
    assert sum(v['constant_endpoint_topology_clips'] for v in endpoints['by_class'].values())==constant
    proof=dict(passed=True,layer_metric_rows=4032,max_independent_metric_difference=maximum,
               population_clips_verified=62159,native_replay_checks_passed=True,all80_layer_equation_checks_passed=True,
               completed_slot_endpoint_records_verified=62159,constant_completed_slot_endpoint_clips=constant,
               method='Torch unordered pair distances and Gram trace ratios independently match NumPy centering/SVD; source/input/hash/OOF provenance checked.',
               limitation='The layer case study is one known cached TRAIN clip, not a population accuracy or causal diagnosis.',
               notes='In population.json totals.*.within_clip_edge_count_std is a legacy name for global frame edge-count std; only root mean_within_clip_edge_count_std is the average within-clip std.',
               training=False,official_validation_used=False,official_test_used=False)
    (ROOT/'reports/GNN/DIAGNOSE_2026-10-30/independent-check.json').write_text(json.dumps(proof,indent=2),encoding='utf-8');print(json.dumps(proof,indent=2))


if __name__=='__main__':main()
