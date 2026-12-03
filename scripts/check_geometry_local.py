"""Technical equivalence on a previously inspected TRAIN clip and exact pinned classes."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from diagnose_known_graph_layers import exact_classes,assemble,sha
import numpy as np
import pandas as pd
import torch
from gar_models.geometry_gate import GeometryTracking

def main():
    torch.set_num_threads(1)
    scope,tracking,_=exact_classes()
    path=ROOT/'runs/dense-technical-20261027/sampled.parquet'
    expected=json.loads((ROOT/'runs/graph-diagnosis-20261030/case-study/report.json').read_text())
    assert sha(path)==expected['raw_source_sha256']
    raw=pd.read_parquet(path,columns=['videoTimeMs','frameNum','period','balls','homePlayers','awayPlayers'])
    parsed=[tracking.parse_frame(row) for _,row in raw.iterrows()]
    xs=tracking.compute_deltas(np.stack([r[0] for r in parsed]))
    edges=np.concatenate([tracking.build_edge_index(xs[t],p[1],'positional')+23*t for t,p in enumerate(parsed)],axis=1)
    batch=dict(x=torch.tensor(tracking.normalize_features(xs).reshape(-1,8)),edge_index=torch.tensor(edges),
        batch=torch.arange(16).repeat_interleave(23),batch_size=1,seq_len=16)
    checkpoint=ROOT/'runs/g02-results-20261029/fold-1-original/selected-checkpoint.pt'
    assert sha(checkpoint)==next(r['checkpoint_sha256'] for r in expected['native_weight_replays'] if r['variant']=='original')
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    results=[]
    for mode in ('zero','geometry'):
        base=assemble(scope,state)
        with torch.inference_mode():before=base(batch)
        wrapped=GeometryTracking(base,mode).eval()
        with torch.inference_mode():after=wrapped(batch)
        torch.testing.assert_close(before,after,rtol=0,atol=0)
        assert sum(p.numel() for p in wrapped.parameters())==180591
        # Enable all parameters and verify the gate actually receives training signal.
        for p in wrapped.parameters():p.requires_grad_(True)
        loss=wrapped(batch).square().sum();loss.backward()
        assert wrapped.gate[-1].bias.grad.abs().sum()>0
        results.append(dict(mode=mode,maximum_logit_error=float((before-after).abs().max()),parameters=180591,gate_gradient=True))
    report=dict(passed=True,training=False,scope='One known TRAIN clip; exact pinned model definitions; local CPU, not native integration',
        clip='train_025108',raw_sha256=sha(path),checkpoint_sha256=sha(checkpoint),checks=results,official_validation_used=False,official_test_used=False)
    output=ROOT/'reports/GNN/G06/local-technical-check-20261101.json';output.parent.mkdir(parents=True,exist_ok=True)
    assert not output.exists();output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
