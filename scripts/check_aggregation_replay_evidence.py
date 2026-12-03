"""Independent local weight/ID/prediction verification of G03 checkpoint mismatch."""
import hashlib
import json
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'runs/g03-replay-diagnosis-20261031';OUT=ROOT/'reports/GNN/G03'


def read(path):return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def index(path):
    rows=read(path)['data'];result={r['id']:r['labels']['action'] for r in rows};assert len(rows)==len(result);return result


def compare(a,b):
    assert a.keys()==b.keys()
    return dict(ids=len(a),label_mismatches=sum(a[k]['label']!=b[k]['label'] for k in a),
                max_confidence_difference=max(abs(a[k]['confidence']-b[k]['confidence']) for k in a))


def main():
    plan=read(OUT/'plan-2026-10-30.json');native=read(DATA/'checkpoint-order-proof.json');diagnosis=read(DATA/'diagnosis.json')
    assert sha(OUT/'plan-2026-10-30.json')==diagnosis['plan_sha256']=='ce75dd54149a08013ca714f501e0007cc9301f106fe48f59c1a702b36d7fbade'
    for name,expected in plan['implementation_sha256'].items():assert sha(ROOT/name)==expected,name
    a=torch.load(DATA/'best_epoch_83.pt',map_location='cpu',weights_only=True)
    b=torch.load(DATA/'best_epoch_86.pt',map_location='cpu',weights_only=True)
    assert a['epoch']==83 and b['epoch']==86 and b['gar_model']['aggregation']=='mean'
    assert sha(DATA/'best_epoch_83.pt')==native['checkpoint83_sha256']
    assert sha(DATA/'best_epoch_86.pt')==native['checkpoint86_sha256']==diagnosis['checkpoint_sha256']
    assert a['state_dict'].keys()==b['state_dict'].keys() and len(a['state_dict'])==347
    assert all(torch.equal(a['state_dict'][k],b['state_dict'][k]) for k in a['state_dict'])
    assert sha(DATA/'predictions_valid_epoch_83.json')==native['history83_sha256']
    assert sha(DATA/'predictions_valid_epoch_86.json')==diagnosis['historical_sha256']=='d8280e42044787ce1e734aab720ef35fffdccca86beeefa2f3fe5bd3245874cc'
    assert sha(DATA/'classification_trainer.py')==native['trainer_source_sha256']
    valid=read(ROOT/'runs/g02-results-20261029/fold-1/manifests/valid.json')
    ids={r['id'] for r in valid['data']};assert len(ids)==8515
    h83=index(DATA/'predictions_valid_epoch_83.json');h86=index(DATA/'predictions_valid_epoch_86.json')
    replays=[index(DATA/f'inner-replay-{i}.json') for i in range(2)]
    assert all(set(r)==ids for r in [h83,h86,*replays])
    against86=[compare(h86,r) for r in replays];against83=[compare(h83,r) for r in replays]
    for r,s in zip(against86,diagnosis['historical_vs_replays']):
        assert r['label_mismatches']==s['label_mismatches']==289 and r['max_confidence_difference']==s['max_confidence_difference']
    for r in against83:assert r['label_mismatches']==0 and r['max_confidence_difference']<=1e-6
    assert compare(*replays)['max_confidence_difference']==0 and compare(*replays)['label_mismatches']==0
    assert native['epoch86_scheduler_messages']==['LR reduced from 1.00e-05 to 1.00e-06 -- reverted to best model']
    source=(DATA/'classification_trainer.py').read_text()
    assert source.index('self.model.load_state_dict(self._best_model_state)')<source.index('if is_better:')<source.index('best_path = self._save_checkpoint("best", epoch + 1, tag="best")')
    proof=dict(passed=True,identical_full_state_entries=347,ids=8515,historical86_vs_replays=against86,
               historical83_vs_replays=against83,replays_identical=True,source_confirms_restore_before_save=True,
               frozen_training_sources_unchanged=51,training=False,outer_assessment_used=False,
               official_validation_used=False,official_test_used=False,
               files={p.name:sha(p) for p in DATA.iterdir() if p.is_file()})
    (OUT/'independent-replay-diagnosis.json').write_text(json.dumps(proof,indent=2));print(json.dumps({k:v for k,v in proof.items() if k!='files'},indent=2))


if __name__=='__main__':main()
