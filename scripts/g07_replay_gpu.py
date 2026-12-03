"""GPU-only inner replay of the two original native selections; no outer reads."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import torch,yaml
from prepare_tracking_run import sha256
from gar_models.dispatch_capture import prediction_difference
from opponent_experiment import validate
from opponent_inference import infer

RUN=Path('/data/fs201484/tg12829/sngar-runs/g07-opponents-20261102-r1')
CASES=[(1,'opponents',54,95,'9d09fbae'),(2,'control',96,97,'a60f3811')]
def read(p):return json.loads(Path(p).read_text())
def main():
    from opensportslib.apis import ClassificationModel
    from opensportslib.models.base.tracking import TrackingModel
    from gar_models.role_tables import RoleTables
    from gar_models.opponent_dataset import OpponentDataset
    torch.set_num_threads(1);assert torch.cuda.is_available() and torch.cuda.device_count()==1;outputs=[]
    for fold,mode,epoch,terminal,uuid in CASES:
        run=RUN/'full'/f's42-f{fold}-{mode}';audit,plan=validate(run)
        checkpoint=run/'checkpoints/graph_conv'/uuid/'best'/f'best_epoch_{epoch}.pt'
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert state['epoch']==epoch and state['monitor']=='balanced_accuracy' and state['mode']=='max'
        output=RUN/'capture-diagnosis'/f'gpu-fold{fold}-{mode}';output.mkdir(exist_ok=False)
        c=yaml.safe_load((run/'config.yaml').read_text());c['SYSTEM']['device']='cuda';c['SYSTEM']['gpu']['count']=1
        for key in ['log_dir','save_dir','work_dir']:c['SYSTEM']['paths'][key]=str(output/key)
        c['DATA']['common']['splits']['valid']['dataloader']['num_workers']=0
        path=output/'config.yaml';path.write_text(yaml.safe_dump(c,sort_keys=False));cfg=ClassificationModel(config=str(path)).config
        tables=RoleTables(plan['role_audit'],plan['role_audit_sha256'])
        training=OpponentDataset(cfg,audit['train']['path'],tables,mode,'train')
        classes=[training.label_map[i] for i in range(10)]
        model=TrackingModel(cfg,torch.device('cuda')).to('cuda');model.load_state_dict(state['state_dict'],strict=True);model.eval()
        start=time.monotonic();replay=infer(cfg,Path(audit['valid']['path']),tables,mode,model,classes,torch.device('cuda'))
        history=checkpoint.parent.parent/str(epoch)/f'predictions_valid_epoch_{epoch}.json'
        last=checkpoint.parent.parent/str(terminal)/f'predictions_valid_epoch_{terminal}.json'
        comparison=prediction_difference(read(history),replay);last_comparison=prediction_difference(read(last),replay)
        (output/'predictions.json').write_text(json.dumps(replay))
        result=dict(diagnostic_only=True,training=False,outer_assessment=False,device='cuda',torch=str(torch.__version__),fold=fold,graph_mode=mode,
            epoch=epoch,terminal_epoch=terminal,checkpoint_sha256=sha256(checkpoint),historical_sha256=sha256(history),
            replay_sha256=sha256(output/'predictions.json'),seconds=time.monotonic()-start,strict_loaded=True,classes=classes,
            original_tolerance=1e-6,snapshot_vs_own_history=comparison,snapshot_vs_terminal_history=last_comparison,
            limitation='GPU diagnostic; does not bypass native epoch-equality protection or authorize outer inference.')
        (output/'result.json').write_text(json.dumps(result,indent=2));outputs.append(result);print(json.dumps(result,indent=2),flush=True)
    (RUN/'capture-diagnosis/gpu-replays.json').write_text(json.dumps(outputs,indent=2))
if __name__=='__main__':main()
