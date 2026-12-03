"""Local technical-only replay on existing cached clip, no native-env claim."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runs/graph-diagnosis-20261030/dependencies')); sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from diagnose_known_graph_layers import exact_classes, assemble
from check_aggregation_loader import verify_mean_layers
from check_role_loader import state_hash
from prepare_tracking_run import sha256
from gar_models.aggregation import configure_aggregation
from gar_models.role_tables import enrich_frame


def main(output):
    if output.exists(): raise ValueError('Never overwrite local proof')
    torch.set_num_threads(1); scope, tracking, _ = exact_classes()
    raw_path = ROOT/'runs/dense-technical-20261027/sampled.parquet'
    expected = json.loads((ROOT/'runs/graph-diagnosis-20261030/case-study/report.json').read_text())
    assert sha256(raw_path) == expected['raw_source_sha256']
    raw = pd.read_parquet(raw_path, columns=['videoTimeMs','frameNum','period','balls','homePlayers','awayPlayers'])
    audit = json.loads((ROOT/'reports/GNN/role-audit-2026-10-28.json').read_text()); codes = None
    for spec in audit['outputs']:
        table = ROOT/'runs/gnn-role-audit-20261028'/Path(spec['overlay']).name
        assert sha256(table) == spec['overlay_sha256']
        with np.load(table, allow_pickle=False) as a:
            match = np.flatnonzero(a['ids'] == b'train_025108')
            if len(match): codes = a['roles'][int(match[0])].copy()
    assert codes is not None
    variants = {}
    for variant in ['original', 'completed']:
        parsed = [tracking.parse_frame(row if variant == 'original' else enrich_frame(row.to_dict(), codes[t])) for t, (_, row) in enumerate(raw.iterrows())]
        xs = tracking.compute_deltas(np.stack([r[0] for r in parsed]))
        edges = np.concatenate([tracking.build_edge_index(xs[t], p[1], 'positional') + 23*t for t,p in enumerate(parsed)], axis=1)
        variants[variant] = dict(x=torch.tensor(tracking.normalize_features(xs).reshape(-1,8)), edge_index=torch.tensor(edges),
                                 batch=torch.arange(16).repeat_interleave(23), batch_size=1, seq_len=16)
    checks = []
    for weights in ['original', 'completed']:
        checkpoint = ROOT/f'runs/g02-results-20261029/fold-1-{weights}/selected-checkpoint.pt'
        assert sha256(checkpoint) == next(r['checkpoint_sha256'] for r in expected['native_weight_replays'] if r['variant'] == weights)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model = assemble(scope, state); before = state_hash(model); rng = torch.get_rng_state().clone()
        configure_aggregation(model, 'sum')
        assert state_hash(model) == before and torch.equal(rng, torch.get_rng_state())
        with torch.inference_mode(): reference = model(variants[weights])
        configure_aggregation(model, 'mean')
        assert state_hash(model) == before and torch.equal(rng, torch.get_rng_state())
        assert sum(p.numel() for p in model.parameters()) == 180510
        with torch.inference_mode(): assert not torch.equal(reference, model(variants[weights]))
        for topology, batch in variants.items():
            moved = {k: v.double() if torch.is_tensor(v) and torch.is_floating_point(v) else v for k, v in batch.items()}
            error = verify_mean_layers(model.double(), moved)
            checks.append(dict(weights=weights, topology=topology, mean_layer_equations=20, maximum_error=error, state_and_rng_unchanged=True))
    report = dict(passed=True, training=False, scope='One previously inspected cached TRAIN clip, no labels/scores; native gate still required',
                  torch=str(torch.__version__), mean_equations_checked=80, checks=checks, parameters=180510,
                  official_validation_used=False, official_test_used=False)
    output.parent.mkdir(parents=True, exist_ok=True); output.write_text(json.dumps(report, indent=2)); print(json.dumps(report, indent=2))


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    main(p.parse_args().output)
