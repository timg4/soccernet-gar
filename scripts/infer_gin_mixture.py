"""G04 CPU full-vector replay on identical verified label-blind original graphs."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from gin_mixture_plan import checked_plan,read
from prepare_tracking_run import sha256
from infer_submission_e01 import blind_collate
from gar_models.fixed_ensemble import canonical_probabilities
from gar_models.gin_mixture import predictions


def execute(plan_path,expected,fold,output,osl_root):
    import opensportslib
    import torch_geometric
    from opensportslib.apis import ClassificationModel
    from opensportslib.core.utils.data import tracking_collate_fn
    from opensportslib.core.utils.seed import seed_worker
    from torch.utils.data import DataLoader
    from gar_models.aggregation import build_model
    from gar_models.role_tables import RoleTables
    from gar_models.role_dataset import RoleTrackingDataset
    plan=checked_plan(plan_path,expected);assert not output.exists()
    assert str(torch.__version__)=='2.12.1+cu130' and torch_geometric.__version__=='2.8.1'
    assert subprocess.check_output(['git','-C',str(osl_root),'rev-parse','HEAD'],text=True).strip()==plan['osl_revision']
    assert not subprocess.check_output(['git','-C',str(osl_root),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assert Path(opensportslib.__file__).resolve().is_relative_to(osl_root)
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(42)
    spec=plan['folds'][fold];manifest=Path(spec['splits']['assessment']['path']);source=read(manifest)
    ids_expected={r['id'] for r in source['data']};assert len(ids_expected)==len(source['data'])
    output.mkdir(parents=True)
    blind=deepcopy(source);blind['data']=[dict(id=r['id'],inputs=r['inputs']) for r in source['data']]
    blind_path=output/'inputs.json';blind_path.write_text(json.dumps(blind))
    descriptors=spec['models'];document=yaml.safe_load(Path(descriptors['E01']['checkpoint_config']).read_text())
    other=yaml.safe_load(Path(descriptors['MEAN']['checkpoint_config']).read_text())
    assert document['MODEL']==other['MODEL'] and document['DATA']['inputs']==other['DATA']['inputs']
    document['SYSTEM']['device']='cpu';document['SYSTEM']['gpu']['count']=0
    for key in ['save_dir','log_dir','work_dir']:document['SYSTEM']['paths'][key]=str(output/key)
    document['DATA']['common']['classes']=descriptors['E01']['classes']
    media_root=str(Path(plan['source_manifest']).parent)
    for role in ['train','valid','test']:
        document['DATA']['common']['splits'][role]['annotation_path']=str(blind_path)
        document['DATA']['common']['splits'][role]['source_path']=media_root
    config_path=output/'inference.yaml';config_path.write_text(yaml.safe_dump(document,sort_keys=False))
    config=ClassificationModel(config=str(config_path)).config;tables=RoleTables(plan['role_audit'],plan['role_audit_sha256'])
    dataset=RoleTrackingDataset(config,str(blind_path),tables,'original','test')
    reference=RoleTrackingDataset(config,str(manifest),tables,'original','valid')
    assert not dataset.transforms and not reference.transforms
    chosen=set()
    for label in plan['canonical_classes']:
        chosen.add(min((r['id'] for r in source['data'] if r['labels']['action']['label']==label),key=lambda sid:hashlib.sha256(sid.encode()).digest()))
    chosen.update(ids_expected&set(plan['technical_known_ids']))
    indices=[i for i,r in enumerate(source['data']) if r['id'] in chosen]
    items=[dataset[i] for i in indices];controls=[reference[i] for i in indices]
    assert [r['id'] for r in items]==[r['id'] for r in controls] and all(item.get('label') is None and 'labels' not in item for item in items)
    actual=blind_collate(items);native=tracking_collate_fn(controls)
    for key in ['x','edge_index','batch']:assert torch.equal(actual[key],native[key]),key
    models={}
    for name,desc in descriptors.items():
        state=torch.load(desc['checkpoint'],map_location='cpu',weights_only=True);meta=state['gar_model']
        assert meta['classes']==desc['classes'] and meta['variant']=='original' and meta['plan_sha256']==desc['training_plan_sha256']
        assert state['monitor']=='balanced_accuracy' and state['mode']=='max'
        if name=='MEAN':assert meta['aggregation']=='mean'
        model=build_model(config,torch.device('cpu'),desc['reduction']);model.load_state_dict(state['state_dict'],strict=True);model.eval()
        assert sum(p.numel() for p in model.parameters())==180510 and all(torch.isfinite(v).all() for v in state['state_dict'].values())
        for parameter in model.parameters():parameter.requires_grad_(False)
        models[name]=model
    (output/'started.json').write_text(json.dumps(dict(plan_sha256=expected,fold=fold,technical_ids=sorted(chosen),
        verified_original_inputs_exact=True,cpu_only=True,training=False),indent=2))
    del reference,items,controls,native,actual
    loader=DataLoader(dataset,batch_size=32,shuffle=False,num_workers=4,drop_last=False,collate_fn=blind_collate,
        worker_init_fn=seed_worker,generator=torch.Generator().manual_seed(42),persistent_workers=True,prefetch_factor=2)
    blocks={k:[] for k in models};ids=[];start=time.monotonic()
    with torch.inference_mode():
        for batch in loader:
            assert 'label' not in batch and 'labels' not in batch
            ids.extend(batch['id'])
            for name,model in models.items():blocks[name].append(model(batch).softmax(-1).numpy())
    seconds=time.monotonic()-start;assert len(ids)==len(set(ids)) and set(ids)==ids_expected
    arrays={name:canonical_probabilities(np.concatenate(values),descriptors[name]['classes'],plan['canonical_classes']).astype(np.float32) for name,values in blocks.items()}
    target=output/'probabilities.npz';np.savez_compressed(target,ids=np.asarray(ids),classes=np.asarray(plan['canonical_classes']),**arrays)
    checks={}
    for name,array in arrays.items():
        replay=predictions(ids,array,plan['canonical_classes'],descriptors[name]['classes'])
        old={r['id']:r['labels']['action'] for r in read(descriptors[name]['previous_predictions'])['data']}
        new={r['id']:r['labels']['action'] for r in replay['data']};assert old.keys()==new.keys()==ids_expected
        mismatches=sum(old[k]['label']!=new[k]['label'] for k in old)
        maximum=max(abs(old[k]['confidence']-new[k]['confidence']) for k in old)
        checks[name]=dict(label_mismatches=mismatches,max_confidence_difference=maximum,strict_load=True,
                          checkpoint_sha256=descriptors[name]['checkpoint_sha256'],passed=mismatches==0 and maximum<=1e-5)
    result=dict(complete=all(c['passed'] for c in checks.values()),plan_sha256=expected,fold=fold,samples=len(ids),
        replay=checks,probabilities_sha256=sha256(target),cpu_inference_seconds=seconds,verified_original_inputs_exact=True,
        cpu_only=True,training=False,official_validation_used=False,official_test_used=False)
    (output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
    assert result['complete'],'Component replay failed; no mixture quality report'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--plan-sha256',required=True)
    p.add_argument('--fold',type=int,choices=range(3),required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--osl-root',type=Path,required=True)
    a=p.parse_args();execute(a.plan.resolve(),a.plan_sha256,a.fold,a.output.resolve(),a.osl_root.resolve())
