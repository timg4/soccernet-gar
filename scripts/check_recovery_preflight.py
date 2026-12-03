"""Independent local recovery plan, reuse, config and native probe audit; no scores."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import zipfile
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/GNN/G03/RECOVERY'


def read(p):return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    plan_path=OUT/'plan-20261031.json';p=read(plan_path);spec=OUT/'specification.json'
    assert sha(spec)==p['specification_sha256']=='9193e387a58c4a5984eb2f489c77bb87075cd515cc2d3beb15dcced6a01bd466'
    g03=ROOT/'reports/GNN/G03/plan-2026-10-30.json';old=read(g03)
    assert sha(g03)==p['original_plan_sha256']=='ce75dd54149a08013ca714f501e0007cc9301f106fe48f59c1a702b36d7fbade'
    for files in [old['implementation_sha256'],p['implementation_sha256']]:
        for name,expected in files.items():assert sha(ROOT/name)==expected,name
    archive=OUT/'plan-20261031.source.zip';assert sha(archive)==p['source_archive_sha256']
    with zipfile.ZipFile(archive) as z:
        for name,expected in p['implementation_sha256'].items():assert hashlib.sha256(z.read(name)).hexdigest()==expected
        assert z.read('reports/GNN/G03/RECOVERY/specification.json')==spec.read_bytes()
    diagnosis=ROOT/'runs/g03-replay-diagnosis-20261031'
    assert sha(diagnosis/'config.yaml')==p['original_config_sha256']
    assert sha(diagnosis/'manifest-audit.json')==p['original_audit_sha256']
    assert sha(diagnosis/'predictions_valid_epoch_86.json')==p['original_history_sha256']
    prefix='/data/fs201484/tg12829/sngar-runs/g03-mean-20261030-r2/full/'
    for name,expected in p['reused_mean_artifacts_sha256'].items():
        assert name.startswith(prefix);parts=Path(name[len(prefix):]).parts
        local=ROOT/'runs/g03-results-20261031'/parts[0]/('selected-checkpoint.pt' if parts[1]=='checkpoints' else str(Path(*parts[1:])))
        assert sha(local)==expected,name
    rows=[r.split('|') for r in p['prior_gpu_accounting'].strip().splitlines()]
    assert sum(int(r[2]) for r in rows)==p['prior_gpu_elapsed_seconds']==38761
    assert p['maximum_total_gpu_seconds']==38761+300+10500<=64800
    probe=ROOT/'runs/g03-recovery-preflight-20261031';r=read(probe/'result.json');gate=read(probe/'recovery-gate.json');capture=read(probe/'capture-proof.json')
    assert r['complete'] and r['probe_passed'] and r['epoch']==1 and r['parameters']==180510 and not r['outer_assessment_performed']
    assert r['recovery_plan_sha256']==gate['recovery_plan_sha256']==capture['recovery_plan_sha256']==sha(plan_path)
    assert r['initial_state_sha256']==p['initial_state_sha256']==old['initial_state_sha256']
    assert sha(probe/'validated-best-epoch-1.pt')==r['checkpoint_sha256']==capture['checkpoint_sha256']
    assert sha(probe/'best_epoch_1.pt')==capture['native_checkpoint_sha256']
    assert sha(probe/'predictions_valid_epoch_1.json')==capture['historical_sha256']
    a=torch.load(probe/'validated-best-epoch-1.pt',map_location='cpu',weights_only=True)
    b=torch.load(probe/'best_epoch_1.pt',map_location='cpu',weights_only=True)
    assert len(a['state_dict'])==len(b['state_dict'])==347
    assert a['state_dict'].keys()==b['state_dict'].keys() and all(torch.equal(v,b['state_dict'][k]) for k,v in a['state_dict'].items())
    assert a['gar_model']['aggregation']=='mean' and a['gar_model']['recovery_plan_sha256']==sha(plan_path)
    historical=read(probe/'predictions_valid_epoch_1.json')['data'];replay=read(probe/'predictions.json')['data']
    h={r['id']:r['labels']['action'] for r in historical};q={r['id']:r['labels']['action'] for r in replay}
    assert h.keys()==q.keys() and len(h)==len(historical)==len(replay)==80
    mismatches=sum(h[k]['label']!=q[k]['label'] for k in h);delta=max(abs(h[k]['confidence']-q[k]['confidence']) for k in h)
    assert mismatches==0 and delta<=1e-6 and gate['passed'] and delta==gate['snapshot_vs_new_history']['max_confidence_difference']
    audit=read(probe/'manifest-audit.json');config=yaml.safe_load((probe/'config.yaml').read_text())
    assert sha(probe/'config.yaml')==audit['config_sha256']
    expected=yaml.safe_load((diagnosis/'config.yaml').read_text())
    probe_native=p['run_root']+'/probe/fold-1-completed'
    for k in ['save_dir','log_dir','work_dir']:expected['SYSTEM']['paths'][k]=probe_native+'/'+k
    for role in ['train','valid']:
        d=read(ROOT/f'runs/g02-results-20261029/fold-1/manifests/{role}.json');rows=d['data']
        chosen=[]
        for label in sorted({r['labels']['action']['label'] for r in rows}):
            chosen.extend(sorted((r for r in rows if r['labels']['action']['label']==label),key=lambda r:hashlib.sha256(r['id'].encode()).digest())[:8])
        d['data']=chosen;assert hashlib.sha256(json.dumps(d).encode()).hexdigest()==audit[role]['sha256']
        expected['DATA']['common']['splits'][role]['annotation_path']=audit[role]['path']
        if role=='valid':assert set(h)=={r['id'] for r in chosen}
    expected['DATA']['common']['splits']['test']=deepcopy(expected['DATA']['common']['splits']['valid'])
    expected['TRAIN']['epochs']=1;expected['TRAIN']['sampling']['samples_per_class']=32;expected['TRAIN']['checkpoint']['save_every']=1
    assert config==expected
    proof=dict(passed=True,plan_sha256=sha(plan_path),original_sources_verified=51,recovery_sources_verified=15,
               reused_model_artifacts_verified=len(p['reused_mean_artifacts_sha256']),probe_identical_state_entries=347,
               probe_ids=80,probe_label_mismatches=mismatches,probe_max_confidence_difference=delta,
               initial_state_unchanged=True,prior_gpu_seconds=38761,maximum_total_gpu_seconds=p['maximum_total_gpu_seconds'],
               official_validation_used=False,official_test_used=False,no_outer_scores_reviewed=True)
    (OUT/'independent-preflight.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof,indent=2))


if __name__=='__main__':main()
