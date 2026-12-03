"""Exercise real reference/role loaders, augmentation, graph construction and initialization."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from prepare_tracking_run import sha256
from gar_models.role_tables import RoleTables, GROUPS

AUDIT_SHA='b9c67515135cb3ff4d227852b63c6cb82971689415ed971d903583cf46ce87a3'
AUDIT='/data/fs201484/tg12829/sngar-runs/gnn-role-audit-20261028/role-audit.json'


def state_hash(model):
    h=hashlib.sha256()
    for name,t in model.state_dict().items():
        h.update(name.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def seeded(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)


def main():
    from opensportslib.apis import ClassificationModel
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.datasets.utils.tracking import parse_frame, compute_deltas, build_edge_index
    from opensportslib.core.utils.data import tracking_collate_fn
    from opensportslib.models.base.tracking import TrackingModel
    from gar_models.role_dataset import RoleTrackingDataset
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--osl-root',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('Never overwrite integration evidence')
    assert subprocess.check_output(['git','-C',str(a.osl_root),'rev-parse','HEAD'],text=True).strip()=='b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68'
    assert not subprocess.check_output(['git','-C',str(a.osl_root),'status','--porcelain','--untracked-files=no'],text=True).strip()
    torch.set_num_threads(1)
    tables=RoleTables(AUDIT,AUDIT_SHA)
    rp=json.loads((ROOT/'reports/RELATIONEN/plan-2026-10-27-r3.json').read_text())
    source_path=Path(rp['train_manifest_path']);assert sha256(source_path)==rp['train_manifest_sha256']
    source=json.loads(source_path.read_text());rows=source['data']
    selected={'train_053719','train_014627','train_006878','train_025108','train_000000'}
    routing=json.loads(Path(rp['routing_path']).read_text())['alignments'];selected.update(sorted(routing)[:2])
    for cls in sorted({r['labels']['action']['label'] for r in rows}):
        selected.add(min((r['id'] for r in rows if r['labels']['action']['label']==cls),key=lambda sid:hashlib.sha256(sid.encode()).hexdigest()))
    source['data']=[r for r in rows if r['id'] in selected];assert len(source['data'])==len(selected)
    a.output.mkdir(parents=True);manifest=a.output/'train-technical.json';manifest.write_text(json.dumps(source))
    config=yaml.safe_load((ROOT/'configs/upstream_tracking.yaml').read_text());config['SYSTEM']['device']='cpu';config['SYSTEM']['gpu']['count']=0
    for k in ['save_dir','log_dir','work_dir']:config['SYSTEM']['paths'][k]=str(a.output/k)
    for role in ['train','valid','test']:
        config['DATA']['common']['splits'][role]['annotation_path']=str(manifest)
        config['DATA']['common']['splits'][role]['source_path']=str(source_path.parent)
    config['TRAIN']['selection'].update(monitor='balanced_accuracy',mode='max')
    config_path=a.output/'config.yaml';config_path.write_text(yaml.safe_dump(config,sort_keys=False))
    cfg=ClassificationModel(config=str(config_path)).config
    proofs=[];changed=0;states=[]
    for split in ['valid','train']:
        ref=build_dataset(cfg,str(manifest),None,split=split)
        original=RoleTrackingDataset(cfg,str(manifest),tables,'original',split)
        completed=RoleTrackingDataset(cfg,str(manifest),tables,'completed',split)
        items=[];controls=[]
        for i in range(len(ref)):
            seeded(42+i);r=ref[i];seeded(42+i);x=original[i];seeded(42+i);y=completed[i]
            assert r['id']==x['id']==y['id'] and r['label']==x['label']==y['label']
            for ga,gb,gc in zip(r['graphs'],x['graphs'],y['graphs']):
                assert torch.equal(ga.x,gb.x) and torch.equal(gb.x,gc.x)
                assert torch.equal(ga.edge_index,gb.edge_index)
                pa={tuple(e) for e in gb.edge_index.T.tolist()};pb={tuple(e) for e in gc.edge_index.T.tolist()}
                assert pa<=pb;changed+=int(pa!=pb)
            # Compare the actual native raw edge builder with audited role codes.
            raw=original._load_tracking_clip(original.samples[i]['video_paths'][0])
            parsed=[parse_frame(row) for _,row in raw.iterrows()];features=compute_deltas(np.stack([z[0] for z in parsed]))
            for t,graph in enumerate(y['graphs']):
                expected=build_edge_index(features[t],[GROUPS[int(code)] for code in tables.codes[y['id']][t]],'positional')
                assert np.array_equal(expected,graph.edge_index.numpy())
            items.append(r);controls.append(x)
        seeded(42);model=TrackingModel(cfg,torch.device('cpu')).eval()
        assert sum(p.numel() for p in model.parameters())==180510
        states.append(state_hash(model))
        with torch.inference_mode():
            old=model(tracking_collate_fn(items));control=model(tracking_collate_fn(controls))
        assert torch.equal(old,control) and torch.isfinite(control).all()
        proofs.append(dict(split=split,clips=len(items),reference_control_features_edges_logits_exact=True,candidate_features_exact=True,candidate_edges_match_audited_codes=True))
    assert len(set(states))==1 and changed>0
    names=['gar_models/role_tables.py','gar_models/role_dataset.py','scripts/check_role_loader.py']
    report=dict(passed=True,technical_only=True,selected_ids=sorted(selected),checks=proofs,changed_frames_counting_both_splits=changed,
                parameters=180510,initial_state_sha256=states[0],role_audit_sha256=AUDIT_SHA,
                source_manifest_sha256=sha256(source_path),implementation_sha256={n:sha256(ROOT/n) for n in names},
                no_performance_scores=True,training=False,official_validation_used=False,official_test_used=False)
    (a.output/'integration.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
