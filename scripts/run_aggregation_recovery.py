"""One original G03 fit observed before rollback; all three inner gates precede outer inference."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from aggregation_recovery import validate_run,read
from prepare_tracking_run import sha256
from check_role_loader import state_hash
from run_aggregation import infer
from analyze_tracking_run import evaluate
from gar_models.validation_capture import ValidationCapture
from gar_models.dispatch_capture import capture_dispatch,prediction_difference


def run_one(run,osl_root):
    import opensportslib
    import torch_geometric
    from opensportslib.apis import ClassificationModel
    from opensportslib.core.trainer.classification_trainer import Trainer_Classification,TrackingTrainerClassification
    from opensportslib.core.utils.seed import set_reproducibility
    from gar_models.aggregation import build_model
    from gar_models.role_dataset import RoleTrackingDataset
    from gar_models.role_tables import RoleTables
    audit,p,parent=validate_run(run);phase=audit['recovery_phase']
    assert not (run/'started.json').exists()
    assert str(torch.__version__)=='2.12.1+cu130' and torch_geometric.__version__=='2.8.1'
    assert subprocess.check_output(['git','-C',str(osl_root),'rev-parse','HEAD'],text=True).strip()==parent['osl_revision']
    assert not subprocess.check_output(['git','-C',str(osl_root),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assert Path(opensportslib.__file__).resolve().is_relative_to(osl_root)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    if phase=='full':
        probe=read(Path(p['run_root'])/'probe/fold-1-completed/result.json')
        assert probe['complete'] and probe['probe_passed'] and probe['recovery_plan_sha256']==audit['recovery_plan_sha256']
        assert sha256(Path(probe['checkpoint']))==probe['checkpoint_sha256']
    config=ClassificationModel(config=str(run/'config.yaml')).config
    tables=RoleTables(parent['role_audit'],parent['role_audit_sha256'])
    datasets={s:RoleTrackingDataset(config,audit[s]['path'],tables,'completed',s) for s in ['train','valid']}
    classes=[datasets['train'].label_map[i] for i in range(10)];assert datasets['train'].label_map==datasets['valid'].label_map
    set_reproducibility(42);device=torch.device('cuda');model=build_model(config,device,'mean').to(device)
    assert state_hash(model)==parent['initial_state_sha256'] and sum(v.numel() for v in model.parameters())==180510
    metadata=dict(factory='gar_models.aggregation.build_model',aggregation='mean',variant='completed',classes=classes,
                  plan_sha256=audit['plan_sha256'],recovery_plan_sha256=audit['recovery_plan_sha256'],
                  implementation_sha256=parent['implementation_sha256'],recovery_implementation_sha256=p['implementation_sha256'],
                  initial_state_sha256=parent['initial_state_sha256'],role_audit_sha256=parent['role_audit_sha256'])
    (run/'started.json').write_text(json.dumps(dict(phase=phase,fold=1,variant='completed',recovery_plan_sha256=audit['recovery_plan_sha256'],
                 plan_sha256=audit['plan_sha256'],initial_state_sha256=state_hash(model),model_metadata=metadata),indent=2))
    capture=ValidationCapture();dispatcher=Trainer_Classification(config);start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    with capture_dispatch(TrackingTrainerClassification,capture) as calls:
        original_checkpoint=Path(dispatcher.train(model,datasets['train'],datasets['valid'])).resolve()
    torch.cuda.synchronize();seconds=time.monotonic()-start;peak=torch.cuda.max_memory_allocated()
    assert len(calls)==1 and capture.state_dict is not None and original_checkpoint.is_relative_to(run)
    original=torch.load(original_checkpoint,map_location='cpu',weights_only=True)
    assert original['epoch']==capture.epoch and capture.epoch==(1 if phase=='probe' else 86)
    history=original_checkpoint.parent.parent/str(capture.epoch)/f'predictions_valid_epoch_{capture.epoch}.json'
    original_history=read(p['original_history']) if phase=='full' else None
    new_history=read(history)
    checkpoint=run/f'validated-best-epoch-{capture.epoch}.pt'
    state=dict(state_dict=capture.state_dict,epoch=capture.epoch,monitor='balanced_accuracy',mode='max',best_metric=capture.metric,
               gar_model=metadata,checkpoint_kind='validated_inference_snapshot_not_training_resume')
    assert all(torch.isfinite(v).all() for v in state['state_dict'].values())
    torch.save(state,checkpoint);checksum=sha256(checkpoint)
    (run/'capture-proof.json').write_text(json.dumps(dict(captured_epoch=capture.epoch,checkpoint_sha256=checksum,
                 native_checkpoint=str(original_checkpoint),native_checkpoint_sha256=sha256(original_checkpoint),
                 historical_predictions=str(history),historical_sha256=sha256(history),training_seconds=seconds,
                 peak_allocated_gpu_bytes=peak,recovery_plan_sha256=audit['recovery_plan_sha256']),indent=2))
    replay_folder=run/'validation-replay';replay_folder.mkdir()
    if phase=='full':
        first=prediction_difference(original_history,new_history)
        (replay_folder/'new-history-vs-original.json').write_text(json.dumps(first,indent=2))
        assert first['passed'],'Original epoch86 historical predictions not reproduced; stop before outer inference'
    else:
        assert all(torch.equal(original['state_dict'][k],capture.state_dict[k]) for k in capture.state_dict)
    del dispatcher,datasets,model,calls,capture;gc.collect();torch.cuda.empty_cache()
    loaded=build_model(config,device,'mean').to(device);loaded.load_state_dict(state['state_dict'],strict=True);loaded.eval()
    replay=infer(config,Path(audit['valid']['path']),tables,'completed',loaded,classes,device)
    (replay_folder/'predictions.json').write_text(json.dumps(replay));second=prediction_difference(new_history,replay)
    gate=dict(passed=second['passed'],snapshot_vs_new_history=second,captured_epoch=state['epoch'],
              checkpoint_sha256=checksum,recovery_plan_sha256=audit['recovery_plan_sha256'],tolerance=1e-6)
    if phase=='full':
        third=prediction_difference(original_history,replay);gate.update(new_history_vs_original=first,snapshot_vs_original=third,
            original_history_sha256=p['original_history_sha256'],passed=first['passed'] and second['passed'] and third['passed'])
    (replay_folder/'recovery-gate.json').write_text(json.dumps(gate,indent=2));assert gate['passed']
    replay_check=dict(passed=True,**{k:second[k] for k in ['label_mismatches','max_confidence_difference']},checkpoint_sha256=checksum,epoch=state['epoch'])
    (replay_folder/'replay-check.json').write_text(json.dumps(replay_check,indent=2))
    if phase=='full':
        assessment=run/'assessment';assessment.mkdir()
        frozen=dict(checkpoint=str(checkpoint),checkpoint_sha256=checksum,plan_sha256=audit['plan_sha256'],
                    recovery_plan_sha256=audit['recovery_plan_sha256'],assessment_manifest_sha256=audit['assessment']['sha256'],
                    inner_replay_passed=True,selected_using='Original inner selection only; captured epoch86, exact class and confidence replay gates')
        (assessment/'frozen-checkpoint.json').write_text(json.dumps(frozen,indent=2))
        predictions=infer(config,Path(audit['assessment']['path']),tables,'completed',loaded,classes,device)
        (assessment/'predictions.json').write_text(json.dumps(predictions))
        report=dict(frozen,metrics=evaluate(read(audit['assessment']['path']),predictions),fold=1,variant='completed',official_validation_used=False,official_test_used=False)
        (assessment/'report.json').write_text(json.dumps(report,indent=2))
    assert sha256(checkpoint)==checksum
    result=dict(complete=True,phase='full' if phase=='full' else 'probe',fold=1,variant='completed',aggregation='mean',epoch=state['epoch'],
                plan_sha256=audit['plan_sha256'],recovery_plan_sha256=audit['recovery_plan_sha256'],checkpoint=str(checkpoint),checkpoint_sha256=checksum,
                parameters=180510,initial_state_sha256=parent['initial_state_sha256'],replay=replay_check,training_seconds=seconds,
                peak_allocated_gpu_bytes=peak,outer_assessment_performed=phase=='full',probe_passed=phase=='probe',
                official_validation_used=False,official_test_used=False)
    (run/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--osl-root',type=Path,required=True)
    a=p.parse_args();run_one(a.run_dir.resolve(),a.osl_root.resolve())
