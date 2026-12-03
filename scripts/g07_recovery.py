"""Authorized G07 continuation: native choices54/96, no training or retuning."""
from pathlib import Path
from copy import deepcopy
import argparse,json,sys,subprocess,zipfile,time,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import opponent_experiment as original
from prepare_tracking_run import sha256

REPORT=ROOT/'reports/GNN/G07/RECOVERY'
RUN=Path('/data/fs201484/tg12829/sngar-runs/g07-recovery-20261102-r1')
PARENT=ROOT/'reports/GNN/G07/plan-20261102.json'
EXPECTED='c1620783c1f980a988fab1d8ec16ab882aa098638c11069e2c9a262adce814cb'
def read(p):return json.loads(Path(p).read_text())
def write(p,obj):Path(p).write_text(json.dumps(obj,indent=2))
def load(path):
    p=read(path);assert p['experiment']=='G07-R2' and sha256(PARENT)==EXPECTED==p['original_plan_sha256']
    original.load(PARENT)
    for n,h in p['sources'].items():assert sha256(ROOT/n)==h,n
    for n,h in p['artifacts'].items():assert sha256(Path(n))==h,n
    assert sha256(Path(p['source_archive']))==p['source_archive_sha256']
    return p

def start():
    assert sha256(PARENT)==EXPECTED
    parent=original.load(PARENT);base=Path(parent['run_root']);REPORT.mkdir(parents=True,exist_ok=True);RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'start-claim.json').open('x') as f:json.dump({'authorization':'User explicit yes to fixed native54/96 continuation'},f)
    gpu=read(base/'capture-diagnosis/gpu-replays.json');cells={};artifacts={str(PARENT):sha256(PARENT)};cases=[]
    for fold in range(3):
        for mode in ('control','opponents'):
            run=base/'full'/f's42-f{fold}-{mode}';original.validate(run)
            for name in ['config.yaml','manifest-audit.json','started.json']:artifacts[str(run/name)]=sha256(run/name)
            if (fold,mode) in [(1,'opponents'),(2,'control')]:
                result=next(r for r in gpu if r['fold']==fold and r['graph_mode']==mode)
                assert result['snapshot_vs_own_history']['passed'] and result['snapshot_vs_own_history']['max_confidence_difference']<=1e-6
                audit_name='inner-history-audit.json' if fold==1 else 'inner-history-audit-control.json';diag=read(base/'capture-diagnosis'/audit_name)
                epoch=54 if fold==1 else 96;terminal=95 if fold==1 else 97
                eligible=[r for r in diag['histories'] if r['epoch']<terminal]
                assert max(eligible,key=lambda r:r['balanced_accuracy'])['epoch']==epoch==diag['native_epoch']==result['epoch']
                checkpoint=Path(diag['native_checkpoint']);assert sha256(checkpoint)==result['checkpoint_sha256']==diag['native_checkpoint_sha256']
                history=Path(next(r for r in diag['histories'] if r['epoch']==epoch)['path'])
                assert sha256(history)==result['historical_sha256']
                cases.append(dict(fold=fold,mode=mode,epoch=epoch,terminal_epoch=terminal,source_run=str(run),checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),history=str(history),historical_sha256=sha256(history)))
                cells[f'{fold}:{mode}']=str(RUN/f's42-f{fold}-{mode}')
                for file in [checkpoint,history,base/'capture-diagnosis'/audit_name]:artifacts[str(file)]=sha256(file)
            else:
                r=read(run/'result.json');assert r['complete'] and r['replay']['passed']
                cells[f'{fold}:{mode}']=str(run)
                for file in [run/'result.json',run/'probabilities.npz',Path(r['checkpoint'])]:artifacts[str(file)]=sha256(file)
    artifacts[str(base/'capture-diagnosis/gpu-replays.json')]=sha256(base/'capture-diagnosis/gpu-replays.json')
    sources=['scripts/g07_recovery.py','scripts/g07_recovery_summary.py','cluster/g07_recovery.sbatch','reports/GNN/G07/RECOVERY/PROTOKOLL.md']
    archive=REPORT/'source-20261102.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,strict_timestamps=False) as z:
        for n in sources:z.write(ROOT/n,n)
    p=dict(experiment='G07-R2',authorization='User 2026-11-02 explicitly approved original native epochs54/96 and missing outer inference, no retraining',
        original_plan=str(PARENT),original_plan_sha256=EXPECTED,run_root=str(RUN),cells=cells,cases=cases,artifacts=artifacts,
        sources={n:sha256(ROOT/n) for n in sources},source_archive=str(archive),source_archive_sha256=sha256(archive),training=False,
        exception='Replace failed observer epoch equality only for two cases with independently proven original eligible native selection plus unchanged strict inner replay.',max_gpu_seconds=900)
    path=REPORT/'plan-20261102.json';assert not path.exists();write(path,p);load(path)
    jid=subprocess.check_output(['sbatch','--parsable','--account=p201484','--output='+str(RUN/'inference-%j.out'),'cluster/g07_recovery.sbatch',str(path)],text=True).strip().split(';')[0]
    record=dict(status='RECOVERY_INFERENCE_SUBMITTED',plan=str(path),plan_sha256=sha256(path),job=jid,run_root=str(RUN),training=False)
    write(REPORT/'ACTIVE_EXECUTION.json',record);print(json.dumps(record,indent=2),flush=True)

def run(path):
    import numpy as np,torch,yaml
    from opensportslib.apis import ClassificationModel
    from opensportslib.models.base.tracking import TrackingModel
    from opensportslib.core.utils.seed import set_reproducibility
    from gar_models.opponent_dataset import OpponentDataset
    from gar_models.role_tables import RoleTables
    from gar_models.dispatch_capture import prediction_difference
    from opponent_inference import infer
    import opensportslib,torch_geometric
    p=load(path);parent=original.load(PARENT);assert torch.cuda.is_available() and torch.cuda.device_count()==1
    osl=Path('/data/fs201484/tg12829/software/opensportslib-gar')
    assert subprocess.check_output(['git','-C',str(osl),'rev-parse','HEAD'],text=True).strip()==parent['osl_revision']
    assert not subprocess.check_output(['git','-C',str(osl),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assert Path(opensportslib.__file__).resolve().is_relative_to(osl)
    assert str(torch.__version__)=='2.12.1+cu130' and torch_geometric.__version__=='2.8.1'
    for case in p['cases']:
        folder=Path(p['cells'][f"{case['fold']}:{case['mode']}"]);folder.mkdir(exist_ok=False)
        source=Path(case['source_run']);a,_=original.validate(source)
        c=yaml.safe_load((source/'config.yaml').read_text())
        for key in ['log_dir','save_dir','work_dir']:c['SYSTEM']['paths'][key]=str(folder/key)
        (folder/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
        a=deepcopy(a);a.update(config_sha256=sha256(folder/'config.yaml'),recovery_plan_sha256=sha256(path),original_config_sha256=sha256(source/'config.yaml'))
        write(folder/'manifest-audit.json',a);metadata=read(source/'started.json');write(folder/'started.json',metadata)
        original.validate(folder)
        cfg=ClassificationModel(config=str(folder/'config.yaml')).config;tables=RoleTables(parent['role_audit'],parent['role_audit_sha256'])
        train=OpponentDataset(cfg,a['train']['path'],tables,case['mode'],'train');classes=[train.label_map[i] for i in range(10)]
        assert classes==metadata['classes']
        set_reproducibility(42);device=torch.device('cuda');model=TrackingModel(cfg,device).to(device)
        state=torch.load(case['checkpoint'],map_location='cpu',weights_only=True)
        assert sha256(Path(case['checkpoint']))==case['checkpoint_sha256'] and state['epoch']==case['epoch'] and state['monitor']=='balanced_accuracy' and state['mode']=='max'
        assert all(torch.isfinite(v).all() for v in state['state_dict'].values())
        model.load_state_dict(state['state_dict'],strict=True);model.eval();start=time.monotonic()
        replay=infer(cfg,Path(a['valid']['path']),tables,case['mode'],model,classes,device)
        gate=prediction_difference(read(case['history']),replay);gate.update(epoch=case['epoch'],native_checkpoint_sha256=case['checkpoint_sha256'])
        write(folder/'inner-replay.json',replay);write(folder/'recovery-gate.json',gate);assert gate['passed'],'Strict original inner replay gate failed; stop before outer inference'
        # Metadata changes only; every tensor stays equal to the unchanged native file.
        state.update(gar_model=metadata,recovery_plan_sha256=sha256(path),checkpoint_kind='native_selected_inference_snapshot_no_retraining')
        checkpoint=folder/'checkpoint.pt';torch.save(state,checkpoint);checksum=sha256(checkpoint)
        gate.update(checkpoint_sha256=checksum);write(folder/'replay-check.json',gate)
        write(folder/'assessment-frozen.json',dict(checkpoint_sha256=checksum,assessment_manifest_sha256=a['assessment']['sha256'],inner_replay_passed=True,recovery_plan_sha256=sha256(path),original_native_epoch=case['epoch'],observer_exception_documented=True))
        ids,probs=original.probabilities(cfg,Path(a['assessment']['path']),tables,model,classes,device,case['mode'])
        assert len(ids)==len(set(ids))==a['assessment']['count'] and set(ids)==original.read_manifest(Path(a['assessment']['path']))[0]
        assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1,atol=1e-5)
        np.savez_compressed(folder/'probabilities.npz',ids=ids,classes=np.asarray(classes),probabilities=probs)
        r=dict(complete=True,**metadata,probe=False,recovery=True,recovery_plan_sha256=sha256(path),checkpoint=str(checkpoint),checkpoint_sha256=checksum,
            replay=gate,native_checkpoint=case['checkpoint'],native_checkpoint_sha256=case['checkpoint_sha256'],historical_predictions=case['history'],historical_sha256=case['historical_sha256'],
            probabilities_sha256=sha256(folder/'probabilities.npz'),training_seconds=None,training_performed=False,inference_seconds=time.monotonic()-start,
            capture_epoch_exception=dict(native_epoch=case['epoch'],terminal_observer_epoch=case['terminal_epoch']),official_validation_used=False,official_test_used=False)
        write(folder/'result.json',r);print(json.dumps(dict(fold=case['fold'],mode=case['mode'],epoch=case['epoch'],replay=gate,outer_inference_complete=True)),flush=True)
        del model,state,train,tables;torch.cuda.empty_cache()
    from g07_recovery_summary import summarize
    summarize(path)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['start','run']);parser.add_argument('plan',type=Path,nargs='?');args=parser.parse_args()
    if args.command=='start':start()
    else:run(args.plan.resolve())
