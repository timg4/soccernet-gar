"""Check the pinned GIN encoder's node-order symmetry on three known TRAIN clips.

Random diagnostic weights, CPU float64, eval mode, no optimizer or class scores.
This checks the graph encoder, not the full R01 pipeline or model performance.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from opensportslib.models.backbones.builder import GraphEncoder
    from opensportslib.datasets.utils.tracking import parse_frame,build_edge_index
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--osl-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if sha(a.manifest)!='21f4696bf1d0ccc94457c2559de83befe2261b12fb8113fd690217f7f7c661ea':
        raise ValueError('Wrong TRAIN manifest')
    if a.output.exists():raise ValueError('Never overwrite a diagnostic')
    rev=subprocess.check_output(['git','-C',str(a.osl_root),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(a.osl_root),'status','--porcelain','--untracked-files=no'],text=True).strip()
    if rev!='b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68' or dirty:raise ValueError('Reference changed')
    source=json.loads(a.manifest.read_text());assert source['hf_split']=='train'
    selected={'train_025108','train_006878','train_018684'}
    inputs=[r for r in source['data'] if r['id'] in selected];assert len(inputs)==3
    torch.set_num_threads(1);torch.manual_seed(20261028)
    model=GraphEncoder(input_dim=8,hidden_dim=64,num_layers=20,conv_type='gin',dropout=.1).double().eval()
    xs=[];es=[];groups=[];frames=0
    for r in inputs:
        path=(a.manifest.parent/r['inputs'][0]['path']).resolve()
        assert path.is_relative_to(a.manifest.parent.resolve())
        rows=pq.read_table(path,columns=['balls','homePlayers','awayPlayers']).to_pylist();assert len(rows)==16
        for row in rows:
            x,pos=parse_frame(row);e=build_edge_index(x,pos,'positional')
            assert np.isfinite(x).all()
            xs.append(torch.tensor(x,dtype=torch.float64));es.append(torch.tensor(e,dtype=torch.long)+frames*23)
            groups.append(torch.full((23,),frames,dtype=torch.long));frames+=1
    x=torch.cat(xs);edges=torch.cat(es,dim=1);batch=torch.cat(groups)
    checks=[]
    with torch.inference_mode():
        baseline=model(x,edges,batch)
        assert baseline.shape==(48,64) and torch.isfinite(baseline).all()
        for seed in [20261028,20261029,20261030]:
            generator=torch.Generator().manual_seed(seed)
            perm=torch.cat([torch.randperm(23,generator=generator)+23*i for i in range(frames)])
            inverse=torch.empty_like(perm);inverse[perm]=torch.arange(len(perm))
            result=model(x[perm],inverse[edges],batch[perm])
            error=(result-baseline).abs().max().item()
            passed=torch.allclose(baseline,result,atol=1e-8,rtol=1e-10)
            checks.append(dict(permutation_seed=seed,maximum_absolute_difference=error,passed=passed))
            if not passed:raise ValueError('Node-order symmetry check failed')
        # Sensitivity control: deliberately fail to remap graph edges.
        wrong=model(x[perm],edges,batch[perm])
        negative_error=(wrong-baseline).abs().max().item()
    report=dict(passed=all(r['passed'] for r in checks),scope='GIN graph encoder only, raw native features, no trained model or class output',
                train_clips=sorted(selected),frames=frames,reference_revision=rev,
                model='20-layer residual GIN with original mean readout',random_weight_seed=20261028,
                dtype='float64',mode='eval',checks=checks,
                deliberate_edge_remapping_error_detected=negative_error>1e-7,
                deliberate_edge_remapping_maximum_change=negative_error,
                model_training=False,trained_weights_read=False,performance_scores=False,
                official_validation_used=False,official_test_used=False,
                script_sha256=sha(__file__),manifest_sha256=sha(a.manifest),
                limitations=['Not a test of full R01 routing, learned accuracy, spatial symmetries, or arbitrary object counts',
                             'Floating-point tolerance is diagnostic; exact bit equality is not required'])
    if not report['deliberate_edge_remapping_error_detected']:
        raise ValueError('Diagnostic did not detect negative-control edge mismatch')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
