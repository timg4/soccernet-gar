"""Prepare and validate the frozen Q03 comparison, never change the G01 folds."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import yaml

from prepare_tracking_run import CLASSES,PROJECT_ROOT,read_manifest,sha256
from prepare_grouped_validation import prepare_run,validate_protocol

FACTORY='gar_models.ball_quality.BallQualityTrackingModel'
VARIANTS=('constant','real')


def smoke_rows(document):
    """Eight fixed IDs per class at most, independent of model performance."""
    selected=[]
    for label in sorted(CLASSES):
        rows=[r for r in document['data'] if r['labels']['action']['label']==label]
        selected.extend(sorted(rows,key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())[:8])
    return selected


def read_plan(path):
    plan=json.loads(path.read_text())
    if plan['experiment']!='Q03' or plan['variants']!=list(VARIANTS) or plan['model_seed']!=42:
        raise ValueError('Unexpected Q03 experiment')
    for relative,expected in plan['implementation_sha256'].items():
        if sha256(PROJECT_ROOT/relative)!=expected:raise ValueError('Frozen implementation changed: '+relative)
    protocol_path=Path(plan['grouped_protocol_path'])
    if sha256(protocol_path)!=plan['grouped_protocol_sha256']:raise ValueError('Changed G01 protocol')
    protocol=validate_protocol(protocol_path)
    if protocol['source']['sha256']!=plan['train_manifest_sha256']:raise ValueError('Different training source')
    if plan['train_manifest_path']!=protocol['source']['path']:raise ValueError('Different source path')
    if sha256(Path(plan['quality_file']))!=plan['quality_file_sha256']:raise ValueError('Changed native quality traces')
    return plan,protocol


def validate_smoke_success(path,plan_path):
    report=json.loads(path.read_text())
    if not report.get('passed') or report['plan_sha256']!=sha256(plan_path):raise ValueError('No matching Q03 smoke proof')
    if {c['variant'] for c in report['checks']}!=set(VARIANTS) or len(report['checks'])!=2:
        raise ValueError('Both comparison variants must pass smoke')
    for check in report['checks']:
        if check['label_mismatches'] or check['max_confidence_difference']>1e-6 or check['parameters']!=180766:
            raise ValueError('Failed smoke replay or architecture')
        if sha256(Path(check['result_path']))!=check['result_sha256']:raise ValueError('Smoke result changed')
        if sha256(Path(check['checkpoint']))!=check['checkpoint_sha256']:raise ValueError('Smoke checkpoint changed')
    return report


def prepare_q03(plan_path,fold,variant,phase,run,smoke_success=None):
    if variant not in VARIANTS or phase not in ('smoke','full'):raise ValueError('Invalid comparison role')
    plan,protocol=read_plan(plan_path)
    if phase=='full':
        if smoke_success is None:raise ValueError('Full Q03 training requires both functional smokes')
        validate_smoke_success(smoke_success,plan_path)
    audit=prepare_run(Path(plan['grouped_protocol_path']),fold,'balanced_accuracy',run)
    audit['source_roles']={role:deepcopy(audit[role]) for role in ('train','valid','assessment')}
    if phase=='smoke':
        for role,report in audit['source_roles'].items():
            original=json.loads(Path(report['path']).read_text())
            original['data']=smoke_rows(original);original['q03_role']='functional smoke only'
            path=run/'smoke-inputs'/role/f'{role}.json';path.parent.mkdir(parents=True)
            path.write_text(json.dumps(original))
            _,audit[role]=read_manifest(path)
    path=run/'config.yaml';config=yaml.safe_load(path.read_text())
    config['MODEL']['components']['tracking_encoder']['source']['name']='gar_ball_quality'
    common=config['DATA']['common']
    for role in ('train','valid'):common['splits'][role]['annotation_path']=audit[role]['path']
    common['splits']['test']=deepcopy(common['splits']['valid'])
    if phase=='smoke':
        config['TRAIN']['epochs']=1;config['TRAIN']['sampling']['samples_per_class']=32
        config['TRAIN']['checkpoint']['save_every']=1
        # Same code path and worker settings as full training, only fewer clips/steps.
    path.write_text(yaml.safe_dump(config,sort_keys=False))
    audit.update(phase='q03_'+phase,experiment='Q03',variant=variant,factory=FACTORY,
                 plan_path=str(plan_path.resolve()),plan_sha256=sha256(plan_path),
                 config_sha256=sha256(path),quality_file=plan['quality_file'],
                 quality_file_sha256=plan['quality_file_sha256'],
                 implementation_sha256=plan['implementation_sha256'],
                 smoke_success_path=str(smoke_success.resolve()) if smoke_success else None,
                 smoke_success_sha256=sha256(smoke_success) if smoke_success else None)
    (run/'manifest-audit.json').write_text(json.dumps(audit,indent=2))
    validate_q03(run)
    return audit


def validate_q03(run):
    audit=json.loads((run/'manifest-audit.json').read_text())
    if audit['factory']!=FACTORY or audit['variant'] not in VARIANTS or audit['phase'] not in ('q03_smoke','q03_full'):
        raise ValueError('Wrong Q03 factory/variant/phase')
    plan_path=Path(audit['plan_path'])
    if sha256(plan_path)!=audit['plan_sha256']:raise ValueError('Q03 plan changed')
    plan,protocol=read_plan(plan_path)
    if audit['implementation_sha256']!=plan['implementation_sha256']:raise ValueError('Different implementation')
    if audit['quality_file']!=plan['quality_file'] or audit['quality_file_sha256']!=plan['quality_file_sha256']:
        raise ValueError('Different quality source')
    if audit['protocol_sha256']!=plan['grouped_protocol_sha256'] or audit['seed']!=plan['model_seed']:
        raise ValueError('Different grouping or seed')
    expected=protocol['folds'][audit['fold']]['splits']
    if audit['source_roles']!=expected:raise ValueError('Different source fold roles')
    for role in ('train','valid','assessment'):
        _,actual=read_manifest(Path(audit[role]['path']))
        if actual!=audit[role]:raise ValueError('Changed Q03 manifest')
        if audit['phase']=='q03_full':
            if actual!=expected[role]:raise ValueError('Full run must use every fixed fold example')
        else:
            source=json.loads(Path(expected[role]['path']).read_text())
            active=json.loads(Path(actual['path']).read_text())
            if active['data']!=smoke_rows(source):raise ValueError('Smoke examples differ from fixed subset')
    config_path=run/'config.yaml'
    if sha256(config_path)!=audit['config_sha256']:raise ValueError('Q03 config changed')
    config=yaml.safe_load(config_path.read_text());common=config['DATA']['common']
    if common['data_root']!=protocol['data_root']:raise ValueError('Unexpected data root')
    for role in ('train','valid'):
        if common['splits'][role]['annotation_path']!=audit[role]['path'] or common['splits'][role]['source_path']!=protocol['media_source']:
            raise ValueError('Unexpected inner training/selection input')
    if common['splits']['test']!=common['splits']['valid']:raise ValueError('Training test alias leaves inner selection')
    if audit['assessment']['path'] in config_path.read_text():raise ValueError('Outer assessment leaked into training config')
    reference=yaml.safe_load((PROJECT_ROOT/'configs/upstream_tracking.yaml').read_text())
    for role in ('train','valid'):
        if common['splits'][role]['dataloader']!=reference['DATA']['common']['splits'][role]['dataloader']:
            raise ValueError('Unexpected training/selection loader settings')
    model=deepcopy(reference['MODEL']);model['components']['tracking_encoder']['source']['name']='gar_ball_quality'
    if config['MODEL']!=model or config['DATA']['inputs']!=reference['DATA']['inputs']:
        raise ValueError('Unexpected model or raw feature pipeline change')
    recipe=deepcopy(plan['training_recipe'])
    if audit['phase']=='q03_smoke':
        recipe['epochs']=1;recipe['sampling']['samples_per_class']=32;recipe['checkpoint']['save_every']=1
    if config['TRAIN']!=recipe:raise ValueError('Training recipe differs from frozen plan')
    if config['SYSTEM']['reproducibility']['seed']!=plan['model_seed']:raise ValueError('Changed model seed')
    if audit['phase']=='q03_full':
        proof=Path(audit['smoke_success_path'])
        if sha256(proof)!=audit['smoke_success_sha256']:raise ValueError('Smoke proof changed')
        validate_smoke_success(proof,plan_path)
    return audit,plan


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--fold',type=int,choices=range(3),required=True)
    p.add_argument('--variant',choices=VARIANTS,required=True);p.add_argument('--phase',choices=['smoke','full'],required=True)
    p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--smoke-success',type=Path)
    a=p.parse_args();result=prepare_q03(a.plan.resolve(),a.fold,a.variant,a.phase,a.run_dir.resolve(),a.smoke_success)
    print(json.dumps({k:result[k] for k in ['phase','variant','fold','plan_sha256']},indent=2))
