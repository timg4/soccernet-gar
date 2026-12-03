"""Functional CUDA check of project temporal and pointwise models, not a score run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gar_models.trajectory import TrackingWithTrajectory
from gar_models.data import AlignedTrackingDataset,trajectory_collate
from prepare_tracking_run import sha256
from train_tracking import OSL_REVISION


def validate_structure(report: dict, audit: dict) -> None:
    if not report.get('complete') or report.get('errors') or report['processed_clips'] != report['expected_clips']:
        raise ValueError('A complete, successful input audit is required')
    for split in ('train','valid'):
        if report['manifests'][split]['sha256'] != audit[split]['sha256']:
            raise ValueError('Input audit does not match the prepared manifests')
        stats=report['splits'][split]
        expected=audit[split]['count']
        if stats['frame_counts'] != {'16':expected}:
            raise ValueError('Prototype requires exactly 16 frames in every clip')
        alignments=report.get('identity_alignments',{}).get(split,{})
        if len(alignments)!=stats['counts'].get('clips_with_identity_changes',0):
            raise ValueError('Identity changes have no complete routing metadata')
        if stats['counts'].get('identity_changes',0) and not alignments:
            raise ValueError('Identity changes have no routing metadata')
        for field in ('unknown_jerseys','duplicate_jerseys',
                      'nonfinite_coordinates','nonpositive_observed_time_gaps'):
            if stats['counts'].get(field,0):
                raise ValueError(f'Input audit blocks a trajectory model: {split}/{field}')


def parameter_hash(model, prefixes: tuple[str,...]) -> str:
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        if name.startswith(prefixes):
            digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--structure-report',type=Path,required=True)
    parser.add_argument('--osl-root',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    import torch
    from torch.utils.data import DataLoader,Subset
    from opensportslib.apis import ClassificationModel
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.models.base.tracking import TrackingModel
    import opensportslib

    revision=subprocess.check_output(['git','-C',str(args.osl_root),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(args.osl_root),'status','--porcelain','--untracked-files=no'],text=True).strip()
    if revision!=OSL_REVISION or dirty or not Path(opensportslib.__file__).resolve().is_relative_to(args.osl_root.resolve()):
        raise RuntimeError('Use the clean pinned OpenSportsLib environment')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Exactly one allocated CUDA GPU is required')
    original=args.source_run/'config.yaml'
    audit=json.loads((args.source_run/'manifest-audit.json').read_text())
    if sha256(original)!=audit['config_sha256']:
        raise ValueError('Source config changed')
    for split in ('train','valid'):
        if sha256(Path(audit[split]['path']))!=audit[split]['sha256']:
            raise ValueError('Source manifest changed')
    structure=json.loads(args.structure_report.read_text())
    validate_structure(structure,audit)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    document=yaml.safe_load(original.read_text())
    for key in ('log_dir','save_dir','work_dir'):
        document['SYSTEM']['paths'][key]=str(args.output_dir/key)
    config_path=args.output_dir/'config.yaml'
    config_path.write_text(yaml.safe_dump(document,sort_keys=False))
    config=ClassificationModel(config=str(config_path)).config
    random.seed(42);torch.manual_seed(42)
    batches={};batch_provenance={}
    for split in ('train','valid'):
        dataset=build_dataset(config,audit[split]['path'],None,split=split)
        indices=[];counts={}
        for index,sample in enumerate(dataset.samples):
            label=sample['label']
            if counts.get(label,0)<2:
                indices.append(index);counts[label]=counts.get(label,0)+1
            if len(counts)==10 and min(counts.values())==2:break
        if len(indices)!=20:raise RuntimeError('Cannot find two examples per class')
        alignments=structure['identity_alignments'][split]
        affected_indices=[i for i,sample in enumerate(dataset.samples) if sample['id'] in alignments][:2]
        indices=list(dict.fromkeys(indices+affected_indices))
        wrapped=AlignedTrackingDataset(dataset,alignments)
        batch=next(iter(DataLoader(Subset(wrapped,indices),batch_size=len(indices),
                                  collate_fn=trajectory_collate,num_workers=0)))
        if alignments and 'trajectory_x' not in batch:
            raise RuntimeError('Prototype check did not exercise identity routing')
        batch_provenance[split]={'sample_ids':batch['id'],
                                'identity_routed_ids':[sid for sid in batch['id'] if sid in alignments],
                                'trajectory_nodes':batch['trajectory_x'].shape[2] if 'trajectory_x' in batch else 23}
        batches[split]={k:v.to('cuda') if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
    reports=[]
    for mode in ('pointwise','temporal'):
        torch.manual_seed(42)
        reference=TrackingModel(config,torch.device('cuda'))
        model=TrackingWithTrajectory(reference,mode).cuda()
        initial_hash=parameter_hash(model,('context_backbone.','context_neck.','head.'))
        parameters=sum(p.numel() for p in model.parameters())
        branch_parameters=sum(p.numel() for p in model.trajectory.parameters())
        optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        losses=[]
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        for _ in range(4):
            model.train();optimizer.zero_grad(set_to_none=True)
            logits=model(batches['train'])
            loss=torch.nn.functional.cross_entropy(logits,batches['train']['labels'])
            if not torch.isfinite(loss):raise RuntimeError('Non-finite prototype loss')
            loss.backward()
            for name,p in model.named_parameters():
                if p.grad is None or not torch.isfinite(p.grad).all():
                    raise RuntimeError(f'Missing/non-finite gradient: {name}')
            if not any(p.grad.abs().sum().item()>0 for p in model.trajectory.parameters()):
                raise RuntimeError('Trajectory branch receives no gradient')
            optimizer.step();losses.append(loss.item())
        torch.cuda.synchronize();seconds=time.perf_counter()-start
        model.eval()
        with torch.no_grad():expected=model(batches['valid'])
        if expected.shape!=(batches['valid']['batch_size'],10) or not torch.isfinite(expected).all():
            raise RuntimeError('Invalid prototype validation logits')
        checkpoint=args.output_dir/f'{mode}.pt'
        torch.save(model.state_dict(),checkpoint)
        reloaded=TrackingWithTrajectory(TrackingModel(config,torch.device('cuda')),mode).cuda()
        reloaded.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True),strict=True)
        reloaded.eval()
        with torch.no_grad():actual=reloaded(batches['valid'])
        # FP32 scatter/reduction kernels can differ by a few ulps after reload.
        # Keep class decisions exact and report the numerical difference.
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
        if not torch.equal(actual.argmax(dim=1),expected.argmax(dim=1)):
            raise RuntimeError('Reload changed a class decision')
        reports.append({'mode':mode,'total_parameters':parameters,'branch_parameters':branch_parameters,
                        'initial_shared_parameter_sha256':initial_hash,'four_step_losses':losses,
                        'four_step_seconds':seconds,'peak_allocated_gpu_mib':torch.cuda.max_memory_allocated()/2**20,
                        'reload_max_logit_difference':(actual-expected).abs().max().item(),
                        'checkpoint_sha256':sha256(checkpoint)})
        print(json.dumps(reports[-1]),flush=True)
        del model,reloaded,optimizer,reference
        torch.cuda.empty_cache()
    if reports[0]['initial_shared_parameter_sha256']!=reports[1]['initial_shared_parameter_sha256']:
        raise RuntimeError('Control and temporal model have different initial context/head weights')
    result={'purpose':'functional prototype check; not a training benchmark or validation score',
            'status':'passed','models':reports,'batches':batch_provenance,'osl_revision':revision,
            'structure_report_sha256':sha256(args.structure_report),
            'implementation_sha256':sha256(ROOT/'gar_models/trajectory.py'),
            'data_adapter_sha256':sha256(ROOT/'gar_models/data.py'),
            'script_sha256':sha256(Path(__file__)),'test_data_read':False}
    (args.output_dir/'prototype-check.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
