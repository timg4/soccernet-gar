"""Frozen single-fold G03 recovery; original training and all prior files stay intact."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import zipfile
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from prepare_tracking_run import sha256,read_manifest
from aggregation_experiment import read_plan as read_g03,validate as validate_g03
from prepare_relation_run import smoke_rows

G03_SHA='ce75dd54149a08013ca714f501e0007cc9301f106fe48f59c1a702b36d7fbade'


def read(path):return json.loads(Path(path).read_text())


def freeze(specification,output):
    if output.exists() or output.with_suffix('.source.zip').exists():raise ValueError('Never replace recovery plan')
    spec=read(specification)
    for name,expected in spec['implementation_sha256'].items():assert sha256(ROOT/name)==expected,name
    parent_path=ROOT/'reports/GNN/G03/plan-2026-10-30.json';assert sha256(parent_path)==G03_SHA
    parent,_=read_g03(parent_path);old=Path(parent['run_root'])/'full/fold-1-completed';audit,_=validate_g03(old)
    assert not (old/'result.json').exists() and not (old/'assessment').exists()
    trainer=Path('/data/fs201484/tg12829/software/opensportslib-gar/opensportslib/core/trainer/classification_trainer.py')
    assert sha256(trainer)==spec['trainer_source_sha256']
    historical=old/'checkpoints/graph_conv/928374b5/86/predictions_valid_epoch_86.json'
    assert sha256(historical)==spec['original_history_sha256']
    reused={}
    for fold in range(3):
        for variant in ['original','completed']:
            if (fold,variant)==(1,'completed'):continue
            run=Path(parent['run_root'])/'full'/f'fold-{fold}-{variant}';a,_=validate_g03(run);r=read(run/'result.json')
            assert r['complete'] and r['replay']['passed'] and r['outer_assessment_performed']
            files=[run/name for name in ['result.json','started.json','manifest-audit.json','config.yaml',
                   'assessment/predictions.json','assessment/report.json','assessment/frozen-checkpoint.json',
                   'validation-replay/predictions.json','validation-replay/replay-check.json']]+[Path(r['checkpoint'])]
            reused.update({str(p):sha256(p) for p in files})
    raw=subprocess.check_output(['sacct','-j','1892814,1892822,1898252','-X','-n','-P','--format=JobID,State,ElapsedRaw'],text=True)
    entries=[line.split('|') for line in raw.strip().splitlines() if line.strip()]
    expected={'1892814','1898252',*('1892822_'+str(i) for i in range(6))}
    assert {line[0] for line in entries}==expected
    assert all(line[1]=='COMPLETED' or line[0]=='1892822_3' and line[1]=='FAILED' for line in entries)
    previous=sum(int(line[2]) for line in entries)
    assert previous+300+10500<=18*3600
    archive=output.with_suffix('.source.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,strict_timestamps=False) as z:
        for name in spec['implementation_sha256']:z.write(ROOT/name,name)
        z.write(specification,specification.relative_to(ROOT).as_posix())
    plan=dict(spec,original_plan=str(parent_path),original_plan_sha256=G03_SHA,original_run=str(old),
              original_config_sha256=sha256(old/'config.yaml'),original_audit_sha256=sha256(old/'manifest-audit.json'),
              original_history=str(historical),reused_mean_artifacts_sha256=reused,
              specification=str(specification.resolve()),specification_sha256=sha256(specification),
              source_archive=str(archive.resolve()),source_archive_sha256=sha256(archive),
              prior_gpu_elapsed_seconds=previous,prior_gpu_accounting=raw,
              maximum_total_gpu_seconds=previous+300+10500,initial_state_sha256=parent['initial_state_sha256'])
    output.write_text(json.dumps(plan,indent=2));load_plan(output)
    print(json.dumps(dict(plan=str(output),plan_sha256=sha256(output),prior_gpu_seconds=previous,maximum_total_gpu_seconds=plan['maximum_total_gpu_seconds']),indent=2))


def load_plan(path):
    p=read(path);assert p['experiment']=='G03-RECOVERY' and p['fold']==1 and p['variant']=='completed'
    assert sha256(Path(p['original_plan']))==p['original_plan_sha256']==G03_SHA
    parent,_=read_g03(Path(p['original_plan']))
    for name,expected in p['implementation_sha256'].items():assert sha256(ROOT/name)==expected,name
    assert sha256(Path(p['specification']))==p['specification_sha256']
    assert sha256(Path(p['source_archive']))==p['source_archive_sha256']
    assert sha256(Path(p['original_history']))==p['original_history_sha256']
    old=Path(p['original_run']);assert sha256(old/'config.yaml')==p['original_config_sha256']
    assert sha256(old/'manifest-audit.json')==p['original_audit_sha256']
    for name,expected in p['reused_mean_artifacts_sha256'].items():assert sha256(Path(name))==expected,name
    return p,parent


def prepare(path,phase):
    p,parent=load_plan(path);assert phase in ['probe','full']
    run=Path(p['run_root'])/phase/'fold-1-completed';run.mkdir(parents=True,exist_ok=False)
    old=Path(p['original_run']);audit=read(old/'manifest-audit.json');config=yaml.safe_load((old/'config.yaml').read_text())
    for key in ['save_dir','log_dir','work_dir']:config['SYSTEM']['paths'][key]=str(run/key)
    if phase=='probe':
        for role in ['train','valid']:
            document=read(audit[role]['path']);document['data']=smoke_rows(document)
            target=run/f'probe-{role}.json';target.write_text(json.dumps(document));_,audit[role]=read_manifest(target)
            config['DATA']['common']['splits'][role]['annotation_path']=str(target)
        config['TRAIN']['epochs']=1;config['TRAIN']['sampling']['samples_per_class']=32;config['TRAIN']['checkpoint']['save_every']=1
    config['DATA']['common']['splits']['test']=deepcopy(config['DATA']['common']['splits']['valid'])
    (run/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    audit.update(phase='full' if phase=='full' else 'recovery_probe',config_sha256=sha256(run/'config.yaml'),
                 recovery_plan=str(path.resolve()),recovery_plan_sha256=sha256(path),recovery_phase=phase)
    (run/'manifest-audit.json').write_text(json.dumps(audit,indent=2));validate_run(run);return run


def validate_run(run):
    a=read(run/'manifest-audit.json');path=Path(a['recovery_plan']);assert sha256(path)==a['recovery_plan_sha256']
    p,parent=load_plan(path);original=read(Path(p['original_run'])/'manifest-audit.json')
    config=yaml.safe_load((run/'config.yaml').read_text());assert sha256(run/'config.yaml')==a['config_sha256']
    expected=yaml.safe_load((Path(p['original_run'])/'config.yaml').read_text())
    for key in ['save_dir','log_dir','work_dir']:expected['SYSTEM']['paths'][key]=str(run/key)
    if a['recovery_phase']=='probe':
        for role in ['train','valid']:
            document=read(original[role]['path']);assert read(a[role]['path'])['data']==smoke_rows(document)
            _,verified=read_manifest(Path(a[role]['path']));assert verified==a[role]
            expected['DATA']['common']['splits'][role]['annotation_path']=a[role]['path']
        expected['TRAIN']['epochs']=1;expected['TRAIN']['sampling']['samples_per_class']=32;expected['TRAIN']['checkpoint']['save_every']=1
    else:
        assert a['recovery_phase']=='full';validate_g03(run)
    expected['DATA']['common']['splits']['test']=deepcopy(expected['DATA']['common']['splits']['valid'])
    assert config==expected and a['fold']==1 and a['variant']=='completed' and a['aggregation']=='mean'
    assert a['assessment']==original['assessment'] and a['source_roles']==original['source_roles']
    return a,p,parent


def verify_result(run,path):
    a,p,parent=validate_run(run);assert a['recovery_phase']=='full'
    result=read(run/'result.json');gate=read(run/'validation-replay/recovery-gate.json')
    assert result['complete'] and result['recovery_plan_sha256']==sha256(path)==gate['recovery_plan_sha256']
    assert gate['passed'] and result['epoch']==gate['captured_epoch']==86
    assert all(gate[name]['passed'] for name in ['new_history_vs_original','snapshot_vs_new_history','snapshot_vs_original'])
    assert sha256(Path(result['checkpoint']))==result['checkpoint_sha256']==gate['checkpoint_sha256']
    assert gate['original_history_sha256']==p['original_history_sha256']
    assert result['outer_assessment_performed'] and not result['official_validation_used'] and not result['official_test_used']
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--specification',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();freeze(a.specification.resolve(),a.output.resolve())
