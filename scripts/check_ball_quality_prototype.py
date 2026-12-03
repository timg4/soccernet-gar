"""CPU-only functional check of Q03 on two native training clips; no fitting."""
from copy import deepcopy
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys

import torch
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from gar_models.ball_quality import BallQualityDataset,BallQualityTrackingModel
from prepare_tracking_run import sha256
from train_tracking import OSL_REVISION


def check(data_root,quality_audit,config_path,osl_root,output):
    import opensportslib
    from opensportslib.apis import ClassificationModel
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.models.base.tracking import TrackingModel
    from opensportslib.core.utils.data import tracking_collate_fn
    revision=subprocess.check_output(['git','-C',str(osl_root),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(osl_root),'status','--porcelain','--untracked-files=no'],text=True).strip()
    if revision!=OSL_REVISION or dirty or not Path(opensportslib.__file__).resolve().is_relative_to(osl_root):
        raise ValueError('Expected clean pinned reference')
    if output.exists():raise ValueError('Refusing to overwrite a prototype check')
    output.mkdir(parents=True)
    audit=json.loads(quality_audit.read_text())
    source_path=data_root/'train/train.json'
    if not audit['complete'] or sha256(source_path)!=audit['source']['sha256']:
        raise ValueError('Unexpected training data')
    quality_file=Path(audit['quality_file'])
    if sha256(quality_file)!=audit['quality_file_sha256']:raise ValueError('Changed quality data')
    selected={'train_018684','train_025108'}
    with gzip.open(quality_file,'rt') as f:
        traces={r['id']:r['ball_trace'] for r in (json.loads(line) for line in f) if r['id'] in selected}
    source=json.loads(source_path.read_text())
    source['data']=[r for r in source['data'] if r['id'] in selected]
    if len(source['data'])!=2 or set(traces)!=selected:raise ValueError('Missing native diagnostic clips')
    tiny=output/'train-clips.json';tiny.write_text(json.dumps(source))
    document=yaml.safe_load(config_path.read_text());document['SYSTEM']['device']='cpu'
    document['SYSTEM']['gpu']['count']=0
    for key in ('log_dir','save_dir','work_dir'):document['SYSTEM']['paths'][key]=str(output/key)
    for role in ('train','valid','test'):
        document['DATA']['common']['splits'][role]['source_path']=str(data_root/'train')
        document['DATA']['common']['splits'][role]['annotation_path']=str(tiny)
    document['DATA']['inputs']['tracking']['params']['preload_data']=False
    config_file=output/'config.yaml';config_file.write_text(yaml.safe_dump(document))
    config=ClassificationModel(config=str(config_file)).config
    torch.manual_seed(42)
    reference=TrackingModel(config,torch.device('cpu')).eval()
    models={variant:BallQualityTrackingModel(deepcopy(reference)).eval() for variant in ['constant','real']}
    # Non-training transforms; media and annotations explicitly point to official train.
    dataset=build_dataset(config,str(tiny),None,split='valid')
    samples=[dataset[i] for i in range(len(dataset))]
    original=tracking_collate_fn(samples)
    with torch.no_grad():expected=reference(original)
    checks={}
    for variant,model in models.items():
        wrapped=BallQualityDataset(samples,traces,variant)
        batch=tracking_collate_fn([wrapped[i] for i in range(len(wrapped))])
        torch.testing.assert_close(batch['x'][:,:8],original['x'],atol=0,rtol=0)
        for key in ['edge_index','batch']:
            torch.testing.assert_close(batch[key],original[key],atol=0,rtol=0)
        with torch.no_grad():logits=model(batch)
        torch.testing.assert_close(logits,expected,atol=1e-5,rtol=1e-5)
        model(batch).square().mean().backward()
        gradient=model.reference.backbone.node_encoder.weight.grad[:,8:]
        if not torch.isfinite(gradient).all() or not gradient.abs().sum().item()>0:
            raise ValueError('No finite nonzero gradient to extra channels')
        checks[variant]={'parameters':sum(p.numel() for p in model.parameters()),
                         'initial_max_absolute_logit_difference':(logits-expected).abs().max().item(),
                         'extra_channel_gradient_l1':gradient.abs().sum().item(),
                         'original_features_edges_and_batch_exact':True}
    if checks['constant']['parameters']!=checks['real']['parameters']:raise ValueError('Unequal parameter counts')
    report={'passed':True,'clips':sorted(selected),'device':'cpu','gpu_used':False,'training_performed':False,
            'accuracy_or_balanced_accuracy_computed':False,'reference_parameters':sum(p.numel() for p in reference.parameters()),
            'variants':checks,'reference_revision':revision,'source_sha256':sha256(source_path),
            'adapter_sha256':sha256(ROOT/'gar_models/ball_quality.py'),'checker_sha256':sha256(Path(__file__)),
            'scope':'Technical adapter/forward/backward check on two native train clips. No optimizer steps, no model performance evidence.'}
    (output/'prototype-check.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for argument in ['data-root','quality-audit','config','osl-root','output-dir']:
        p.add_argument('--'+argument,type=Path,required=True)
    a=p.parse_args();check(a.data_root.resolve(),a.quality_audit.resolve(),a.config.resolve(),a.osl_root.resolve(),a.output_dir.resolve())
