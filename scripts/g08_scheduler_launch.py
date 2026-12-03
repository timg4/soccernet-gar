"""G08 technical continuation: complete existing uniform probe, never refit it."""
from pathlib import Path
import sys,json,argparse,gc
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import readout_execution as execution
from prepare_tracking_run import sha256
PLAN=ROOT/'reports/GNN/G08/plan-20261103.json'
REPAIR=ROOT/'reports/GNN/G08/technical-repair-20261103.json'

def read(p):return json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(d,indent=2))
def verify():
    repair=read(REPAIR);assert sha256(PLAN)==repair['plan_sha256']=='7013d6d4ad5ee8681890bf832e2893123843bb67f6dfa14c31e925d2a210c59e'
    for n,h in repair['sources'].items():assert sha256(ROOT/n)==h,n
    original=(ROOT/'scripts/readout_experiment.py').read_text();fixed=(ROOT/'scripts/readout_execution.py').read_text()
    assert original.replace('assert native.is_relative_to(run) and len(calls)==1 and capture.state_dict is not None','assert native.is_relative_to(run) and len(calls)==1 and capture.observations')==fixed
    execution.load(PLAN);return repair

def finish_uniform():
    import torch
    from opensportslib.apis import ClassificationModel
    from opensportslib.core.utils.seed import set_reproducibility
    from gar_models.role_tables import RoleTables
    from gar_models.node_readout import build_model
    from gar_models.dispatch_capture import prediction_difference
    from run_aggregation import infer
    repair=verify();p=execution.load(PLAN);folder=Path(p['run_root'])/'probe/s42-f0-uniform';a,_=execution.validate(folder)
    assert a['probe'] and not (folder/'result.json').exists() and not (folder/'validated-best-epoch-1.pt').exists()
    native=Path(repair['native_checkpoint']);history=Path(repair['inner_history'])
    assert sha256(native)==repair['native_checkpoint_sha256'] and sha256(history)==repair['inner_history_sha256']
    state=torch.load(native,map_location='cpu',weights_only=True);metadata=read(folder/'started.json')
    assert state['epoch']==1 and state['monitor']=='balanced_accuracy' and state['mode']=='max' and metadata['spatial_readout']=='uniform'
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    cfg=ClassificationModel(config=str(folder/'config.yaml')).config;device=torch.device('cuda');set_reproducibility(42)
    model=build_model(cfg,device,'uniform');model.load_state_dict(state['state_dict'],strict=True);model.eval()
    tables=RoleTables(p['role_audit'],p['role_audit_sha256'])
    replay=infer(cfg,Path(a['valid']['path']),tables,'original',model,metadata['classes'],device)
    gate=prediction_difference(read(history),replay);assert gate['passed'],'Stop: original probe weights do not reproduce their own inner history'
    write(folder/'inner-replay-recovery.json',replay)
    state.update(gar_model=metadata,checkpoint_kind='native_single_epoch_probe_snapshot_no_training_repetition')
    checkpoint=folder/'validated-best-epoch-1.pt';torch.save(state,checkpoint);checksum=sha256(checkpoint)
    gate.update(checkpoint_sha256=checksum,epoch=1);write(folder/'replay-check.json',gate)
    write(folder/'native-selection-proof.json',dict(native_epoch=1,last_observed_epoch=1,observed_epochs=1,selection='Unchanged original single-epoch probe checkpoint; no LR rollback or terminal epoch alternative',technical_recovery=True))
    write(folder/'result.json',dict(complete=True,**metadata,probe=True,checkpoint=str(checkpoint),checkpoint_sha256=checksum,replay=gate,training_seconds=None,training_repeated=False,native_checkpoint=str(native),native_checkpoint_sha256=sha256(native),historical_predictions=str(history),historical_sha256=sha256(history),probabilities_sha256=None,official_validation_used=False,official_test_used=False))
    del model,state,tables;gc.collect();torch.cuda.empty_cache()

def start():
    verify();p=execution.load(PLAN);root=Path(p['run_root'])
    with (root/'launch-r2-claim.json').open('x') as f:json.dump(dict(plan_sha256=sha256(PLAN),repair_sha256=sha256(REPAIR)),f)
    assert not (root/'probe/s42-f0-attention/started.json').exists() and not (root/'full-claimed.json').exists()
    probe=execution.submit(['--time=00:13:16','--output='+str(root/'probe-r2-%j.out'),'cluster/readout_execution_r2.sbatch','probe',str(PLAN)])
    record=dict(status='PROBE_TECHNICAL_CONTINUATION_SUBMITTED',plan=str(PLAN),plan_sha256=sha256(PLAN),original_probe_job='1903694',cancelled_original_gate='1903695',probe_job=probe,run_root=str(root),technical_repair_sha256=sha256(REPAIR),no_training_repetition=True)
    write(execution.REPORT/'ACTIVE_EXECUTION.json',record)
    cpu=execution.submit(['--dependency=afterok:'+probe,'--output='+str(root/'gate-r2-%j.out'),'cluster/readout_execution_cpu_r2.sbatch','continue',str(PLAN)])
    record['continuation_job']=cpu;write(execution.REPORT/'ACTIVE_EXECUTION.json',record);print(json.dumps(record,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['start','probe','continue','full','summary']);parser.add_argument('plan',type=Path);args=parser.parse_args()
    assert args.plan.resolve()==PLAN;verify()
    original=execution.submit
    execution.submit=lambda a:original([v.replace('cluster/readout_experiment.sbatch','cluster/readout_execution_r2.sbatch').replace('cluster/readout_experiment_cpu.sbatch','cluster/readout_execution_cpu_r2.sbatch') for v in a])
    if args.command=='start':start()
    elif args.command=='probe':
        finish_uniform();execution.run_one(Path(execution.load(PLAN)['run_root'])/'probe/s42-f0-attention')
    elif args.command=='continue':execution.advance(PLAN)
    elif args.command=='summary':execution.summarize(PLAN)
    else:
        import os
        folder=(Path(execution.load(PLAN)['run_root'])/'full-ledger.txt').read_text().splitlines()[int(os.environ['SLURM_ARRAY_TASK_ID'])];execution.run_one(Path(folder))
