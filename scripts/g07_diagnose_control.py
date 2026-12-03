"""Read-only inner-selection diagnosis; no fitting or outer assessment."""
from pathlib import Path
import json,hashlib
import torch
from sklearn.metrics import balanced_accuracy_score
ROOT=Path('/data/fs201484/tg12829/sngar-runs/g07-opponents-20261102-r1')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    run=ROOT/'full/s42-f2-control';audit=read(run/'manifest-audit.json')
    checkpoints=list((run/'checkpoints').glob('graph_conv/*/best/best_epoch_96.pt'));assert len(checkpoints)==1
    path=checkpoints[0];state=torch.load(path,map_location='cpu',weights_only=True)
    truth={r['id']:r['labels']['action']['label'] for r in read(Path(audit['valid']['path']))['data']}
    histories=[]
    for f in sorted(path.parent.parent.glob('*/predictions_valid_epoch_*.json'),key=lambda p:int(p.parent.name)):
        pred={r['id']:r['labels']['action']['label'] for r in read(f)['data']};assert pred.keys()==truth.keys()
        ids=sorted(truth);ba=balanced_accuracy_score([truth[i] for i in ids],[pred[i] for i in ids])
        histories.append(dict(epoch=int(f.parent.name),balanced_accuracy=ba,path=str(f),sha256=sha(f)))
    best=max(histories,key=lambda h:h['balanced_accuracy'])
    result=dict(training=False,outer_assessment=False,native_checkpoint=str(path),native_checkpoint_sha256=sha(path),native_epoch=state['epoch'],monitor=state['monitor'],mode=state['mode'],native_best_metric=float(state['best_metric']),maximum_inner_history=best,final_inner_history=histories[-1],histories=histories,plan_sha256=audit['plan_sha256'])
    folder=ROOT/'capture-diagnosis';folder.mkdir(exist_ok=True);target=folder/'inner-history-audit-control.json'
    assert not target.exists();target.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='histories'},indent=2))
if __name__=='__main__':main()
