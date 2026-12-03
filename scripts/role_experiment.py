"""G02 role-only graph experiment: immutable sources, preparation and validation."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import zipfile
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from prepare_tracking_run import sha256, read_manifest
from prepare_grouped_validation import validate_protocol, prepare_run
from prepare_relation_run import smoke_rows

VARIANTS=('original','completed')


def read_plan(path):
    p=json.loads(path.read_text())
    if p['experiment']!='G02' or p['variants']!=list(VARIANTS):raise ValueError('Different role experiment')
    for name,expected in p['implementation_sha256'].items():
        if sha256(ROOT/name)!=expected:raise ValueError('Changed frozen source: '+name)
    for key in ['source_archive','integration','role_audit','protocol_path']:
        if sha256(Path(p[key]))!=p[key+'_sha256']:raise ValueError('Changed evidence: '+key)
    proof=json.loads(Path(p['integration']).read_text())
    if not proof['passed'] or proof['training'] or proof['initial_state_sha256']!=p['initial_state_sha256']:raise ValueError('Different loader integration')
    protocol=validate_protocol(Path(p['protocol_path']))
    if protocol['source']['sha256']!=p['source_manifest_sha256']:raise ValueError('Different original TRAIN')
    for name,expected in p['role_artifacts_sha256'].items():
        if sha256(Path(name))!=expected:raise ValueError('Changed role artifact')
    return p,protocol


def freeze(integration, output):
    if output.exists() or output.with_suffix('.source.zip').exists():raise ValueError('Never overwrite frozen plan/archive')
    proof=json.loads(integration.read_text());assert proof['passed'] and not proof['training']
    rpath=ROOT/'reports/RELATIONEN/plan-2026-10-27-r3.json';r=json.loads(rpath.read_text())
    assert sha256(rpath)=='c7780151a31a5833fdaa753df652b8d76cfd05b21dc504806b2dd82350fdb836'
    report=Path('/data/fs201484/tg12829/sngar-runs/gnn-role-audit-20261028/role-audit.json')
    assert sha256(report)==proof['role_audit_sha256'];roles=json.loads(report.read_text());assert roles['ready_for_controlled_training']
    files=dict(r['implementation_sha256'])
    extra=['gar_models/role_tables.py','gar_models/role_dataset.py','gar_models/role_overlay.py','gar_models/submission_io.py',
           'scripts/check_role_loader.py','scripts/role_experiment.py','scripts/run_roles.py','scripts/summarize_roles.py',
           'scripts/continue_roles.py','tests/test_role_tables.py','cluster/roles.sbatch','cluster/continue_roles.sbatch','cluster/summarize_roles.sbatch']
    for name in extra:files[name]=sha256(ROOT/name)
    for name,expected in proof['implementation_sha256'].items():assert files[name]==expected
    for name,expected in r['implementation_sha256'].items():assert sha256(ROOT/name)==expected
    artifact={}
    for spec in roles['outputs']:
        for key in ['overlay','audit']:
            assert sha256(Path(spec[key]))==spec[key+'_sha256'];artifact[spec[key]]=spec[key+'_sha256']
    output.parent.mkdir(parents=True,exist_ok=True);archive=output.with_suffix('.source.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,strict_timestamps=False) as z:
        for name in files:z.write(ROOT/name,name)
    plan=dict(experiment='G02',date='2026-10-29',authorization='User approved implementing the role loader and controlled training comparison after E02.',
              variants=list(VARIANTS),model_seed=42,parameters=180510,initial_state_sha256=proof['initial_state_sha256'],
              hypothesis='Does filling only missing tactical roles improve pooled ten-class BA of the unchanged GIN/E01 graph classifier?',
              criterion='Completed-original pooled ten-class BA>0; at least2/3 positive folds; paired whole-game95%bootstrap lower>0. No automatic adoption.',
              bootstrap={'repeats':10000,'seed':20261029},training_recipe=r['training_recipe'],
              architecture='Unchanged TrackingModel: GIN20x64, spatial mean, temporal max with position encoding;180510 trainable parameters.',
              data='Same16 original frames/eight numeric features, deltas, flags, missing observations and preprocessing. Original variant disables role filling; completed fills only audited missing positionGroup before original edge builder. No opponent edges or dense frames added.',
              training_loop='Unmodified pinned Trainer_Classification.train builds the original loaders/optimizer/sampler and TrackingTrainerClassification.train performs training; dataset subclass only.',
              source_manifest=r['train_manifest_path'],source_manifest_sha256=r['train_manifest_sha256'],
              protocol_path=r['grouped_protocol_path'],protocol_path_sha256=r['grouped_protocol_sha256'],
              role_audit=str(report),role_audit_sha256=sha256(report),role_artifacts_sha256=artifact,
              integration=str(integration.resolve()),integration_sha256=sha256(integration),
              implementation_sha256=files,source_archive=str(archive.resolve()),source_archive_sha256=sha256(archive),
              osl_revision='b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68',
              run_root='/data/fs201484/tg12829/sngar-runs/g02-roles-20261029-r1',
              smoke='Both variants fold0, first8/class by SHA256(ID) in inner train/valid only;1 epoch,32 draws/class; exact class replay and max confidence error<=1e-6. No outer predictions or quality criteria.',
              resources={'full_runs':6,'gpus_per_run':1,'max_concurrent_gpus':2,'full_task_wall_seconds':10500,'smoke_wall_seconds':300,'total_gpu_hours_cap':18,'maximum_initial_allocation_hours':17+35/60},
              limitations=['All G01 games are known development evidence; no independent final confirmation.',
                          'Fixed OOF game bootstrap excludes adaptive research and retraining uncertainty; folds share training games.',
                          'More graph edges may help or harm; source roles are not guaranteed perfect football semantics.'],
              official_validation_used=False,official_test_used=False)
    output.write_text(json.dumps(plan,indent=2));read_plan(output)
    print(json.dumps(dict(plan=str(output),plan_sha256=sha256(output),source_archive_sha256=sha256(archive)),indent=2))


def prepare(plan_path,fold,variant,phase):
    p,protocol=read_plan(plan_path)
    if variant not in VARIANTS or phase not in ['smoke','full']:raise ValueError('Invalid phase/variant')
    run=Path(p['run_root'])/phase/f'fold-{fold}-{variant}'
    audit=prepare_run(Path(p['protocol_path']),fold,'balanced_accuracy',run)
    audit['source_roles']=deepcopy(protocol['folds'][fold]['splits'])
    config=yaml.safe_load((run/'config.yaml').read_text())
    if phase=='smoke':
        for role in ['train','valid']:
            d=json.loads(Path(audit[role]['path']).read_text());d['data']=smoke_rows(d)
            target=run/f'smoke-{role}.json';target.write_text(json.dumps(d));_,audit[role]=read_manifest(target)
            config['DATA']['common']['splits'][role]['annotation_path']=str(target)
        config['TRAIN']['epochs']=1;config['TRAIN']['sampling']['samples_per_class']=32;config['TRAIN']['checkpoint']['save_every']=1
    config['DATA']['common']['splits']['test']=deepcopy(config['DATA']['common']['splits']['valid'])
    (run/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    audit.update(experiment='G02',phase=phase,variant=variant,plan_path=str(plan_path.resolve()),plan_sha256=sha256(plan_path),config_sha256=sha256(run/'config.yaml'))
    (run/'manifest-audit.json').write_text(json.dumps(audit,indent=2));validate(run);return run


def validate(run):
    a=json.loads((run/'manifest-audit.json').read_text());path=Path(a['plan_path'])
    if sha256(path)!=a['plan_sha256']:raise ValueError('Changed scientific plan')
    p,protocol=read_plan(path)
    if a['variant'] not in VARIANTS or a['phase'] not in ['smoke','full'] or a['experiment']!='G02':raise ValueError('Different run')
    if a['source_roles']!=protocol['folds'][a['fold']]['splits']:raise ValueError('Changed original game roles')
    config_path=run/'config.yaml';assert sha256(config_path)==a['config_sha256'];c=yaml.safe_load(config_path.read_text())
    ref=yaml.safe_load((ROOT/'configs/upstream_tracking.yaml').read_text());assert c['MODEL']==ref['MODEL'] and c['DATA']['inputs']==ref['DATA']['inputs']
    recipe=deepcopy(p['training_recipe'])
    if a['phase']=='smoke':recipe['epochs']=1;recipe['sampling']['samples_per_class']=32;recipe['checkpoint']['save_every']=1
    assert c['TRAIN']==recipe and c['SYSTEM']['reproducibility']['seed']==42
    for role in ['train','valid']:
        _,actual=read_manifest(Path(a[role]['path']));assert actual==a[role]
        assert c['DATA']['common']['splits'][role]['annotation_path']==a[role]['path']
        assert c['DATA']['common']['splits'][role]['source_path']==protocol['media_source']
        assert c['DATA']['common']['splits'][role]['dataloader']==ref['DATA']['common']['splits'][role]['dataloader']
        expected=json.loads(Path(a['source_roles'][role]['path']).read_text())['data']
        if a['phase']=='smoke':expected=smoke_rows({'data':expected})
        assert json.loads(Path(a[role]['path']).read_text())['data']==expected
    assert c['DATA']['common']['splits']['test']==c['DATA']['common']['splits']['valid'] and a['assessment']['path'] not in config_path.read_text()
    assert a['assessment']==a['source_roles']['assessment'] and sha256(Path(a['assessment']['path']))==a['assessment']['sha256']
    return a,p


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--integration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();freeze(a.integration,a.output)
