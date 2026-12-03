"""Preserve complete G02 evidence and strictly reload all six actual models on CPU."""
import argparse
import json
from pathlib import Path
import sys
import tarfile
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from role_experiment import read_plan,validate,VARIANTS
from prepare_tracking_run import sha256


def main():
    from opensportslib.apis import ClassificationModel
    from opensportslib.models.base.tracking import TrackingModel
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    plan,protocol=read_plan(a.plan);root=Path(plan['run_root'])
    summary_path=root/'summary.json';summary=json.loads(summary_path.read_text())
    assert summary['complete'] and summary['plan_sha256']==sha256(a.plan)
    if a.output.exists():raise ValueError('Never overwrite an inspected export')
    runs=[root/'full'/f'fold-{i}-{v}' for i in range(3) for v in VARIANTS]
    assert all((r/'result.json').is_file() for r in runs)
    a.output.mkdir(parents=True);torch.set_num_threads(1);checks=[];selected=[]
    for run in runs:
        audit,_=validate(run);result=json.loads((run/'result.json').read_text());checkpoint=Path(result['checkpoint'])
        assert result['complete'] and result['phase']=='full' and result['outer_assessment_performed']
        assert sha256(checkpoint)==result['checkpoint_sha256'] and result['replay']['passed']
        state=torch.load(checkpoint,map_location='cpu',weights_only=True);meta=state['gar_model']
        assert meta['variant']==audit['variant'] and meta['plan_sha256']==sha256(a.plan)
        assert meta['initial_state_sha256']==plan['initial_state_sha256'] and meta['implementation_sha256']==plan['implementation_sha256']
        assert state['monitor']=='balanced_accuracy' and state['mode']=='max'
        config_path=checkpoint.parent/'config.yaml';doc=yaml.safe_load(config_path.read_text())
        assert doc['DATA']['common']['classes']==meta['classes']
        for k in ['save_dir','work_dir','log_dir']:doc['SYSTEM']['paths'][k]=str(a.output/f'cpu-{audit["fold"]}-{audit["variant"]}'/k)
        doc['SYSTEM']['device']='cpu';doc['SYSTEM']['gpu']['count']=0
        cpu_config=a.output/f'cpu-{audit["fold"]}-{audit["variant"]}.yaml';cpu_config.write_text(yaml.safe_dump(doc,sort_keys=False))
        config=ClassificationModel(config=str(cpu_config)).config;model=TrackingModel(config,torch.device('cpu')).eval()
        model.load_state_dict(state['state_dict'],strict=True)
        assert sum(t.numel() for t in model.parameters())==plan['parameters']==180510
        assert all(torch.isfinite(t).all().item() for t in state['state_dict'].values())
        historical=checkpoint.parent.parent/str(state['epoch'])/f'predictions_valid_epoch_{state["epoch"]}.json'
        assert historical.is_file()
        checks.append(dict(fold=audit['fold'],variant=audit['variant'],epoch=state['epoch'],parameters=180510,
                           strict_cpu_load=True,checkpoint_sha256=sha256(checkpoint)))
        selected.append((run,audit,checkpoint,config_path,historical));del model,state
    check_path=a.output/'checkpoint-checks.json';check_path.write_text(json.dumps(checks,indent=2))
    files={};archive=a.output/'g02-results.tar.gz'
    with tarfile.open(archive,'w:gz',dereference=True) as tar:
        def add(path,name):
            path=Path(path)
            assert path.is_file() and name not in files
            files[name]=sha256(path);tar.add(path,arcname=name,recursive=False)
        for path,name in [(a.plan,'plan.json'),(plan['source_archive'],'source.zip'),(plan['source_manifest'],'source-train.json'),
                          (summary_path,'summary.json'),(plan['protocol_path'],'protocol.json'),(plan['role_audit'],'role-audit.json'),
                          (plan['integration'],'integration.json'),(check_path,'checkpoint-checks.json'),(root/'smoke-proof.json','smoke-proof.json'),
                          (root/'full-jobs.json','full-jobs.json'),(root/'full-runs.txt','full-runs.txt')]:add(path,name)
        for f in protocol['folds']:
            for role,entry in f['splits'].items():add(entry['path'],f'fold-{f["fold"]}/manifests/{role}.json')
        for run,audit,checkpoint,config_path,historical in selected:
            prefix=f'fold-{audit["fold"]}-{audit["variant"]}'
            for rel in ['manifest-audit.json','config.yaml','started.json','result.json','validation-replay/predictions.json',
                        'validation-replay/replay-check.json','assessment/frozen-checkpoint.json','assessment/report.json','assessment/predictions.json']:
                add(run/rel,prefix+'/'+rel)
            add(checkpoint,prefix+'/selected-checkpoint.pt');add(config_path,prefix+'/checkpoint-config.yaml')
            add(historical,prefix+'/selected-epoch-predictions.json')
    manifest=dict(complete=True,plan_sha256=sha256(a.plan),archive_sha256=sha256(archive),archive_bytes=archive.stat().st_size,
                  files=files,checkpoint_checks=checks,export_script_sha256=sha256(Path(__file__)))
    (a.output/'export-manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({k:manifest[k] for k in ['complete','archive_sha256','archive_bytes']},indent=2),flush=True)


if __name__=='__main__':main()
