"""G04: immutable 50/50 E01-SUM plus original-role MEAN; no new fitting."""
import argparse
import json
from pathlib import Path
import sys
import zipfile
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from prepare_tracking_run import sha256
from aggregation_experiment import read_plan as read_g03


def read(path):return json.loads(Path(path).read_text())


def freeze(specification,output):
    if output.exists() or output.with_suffix('.source.zip').exists():raise ValueError('Never overwrite frozen G04 plan')
    spec=read(specification)
    for name,digest in spec['implementation_sha256'].items():assert sha256(ROOT/name)==digest,name
    g03_path=ROOT/'reports/GNN/G03/plan-2026-10-30.json';assert sha256(g03_path)==spec['g03_plan_sha256']
    g03,protocol=read_g03(g03_path)
    proof_path=ROOT/'reports/GNN/G03/independent-result-check-20261031.json';assert sha256(proof_path)==spec['g03_independent_check_sha256']
    proof=read(proof_path);assert proof['passed'] and proof['models_strictly_loaded']==12
    summary_path=Path('/data/fs201484/tg12829/sngar-runs/g03-recovery-20261031-r1/summary.json')
    assert sha256(summary_path)==spec['g03_summary_sha256'];summary=read(summary_path);assert summary['complete']
    folds=[]
    for f in protocol['folds']:
        number=f['fold'];models={}
        for name,cell in [('E01','original_sum'),('MEAN','original_mean')]:
            run=Path(next(r['run_dir'] for r in g03['control_runs'] if r['fold']==number and r['variant']=='original')) if name=='E01' else Path(g03['run_root'])/'full'/f'fold-{number}-original'
            result=read(run/'result.json');report=read(run/'assessment/report.json');checkpoint=Path(result['checkpoint'])
            assert result['complete'] and result['replay']['passed'] and result['outer_assessment_performed']
            assert not result['official_validation_used'] and not result['official_test_used']
            assert report['metrics']==next(r['metrics'] for r in summary['folds'] if r['fold']==number and r['cell']==cell)
            cp_sha=sha256(checkpoint);assert cp_sha==result['checkpoint_sha256']==report['checkpoint_sha256']
            assert cp_sha==next(r['checkpoint_sha256'] for r in proof['strict_checkpoint_checks'] if r['fold']==number and r['cell']==cell)
            checkpoint_config=checkpoint.parent/'config.yaml';classes=yaml.safe_load(checkpoint_config.read_text())['DATA']['common']['classes']
            assert len(classes)==len(set(classes))==10
            assert set(classes)=={row['label'] for row in report['metrics']['per_class']}
            paths=dict(checkpoint=checkpoint,config=run/'config.yaml',checkpoint_config=checkpoint_config,
                       previous_predictions=run/'assessment/predictions.json',manifest_audit=run/'manifest-audit.json',result=run/'result.json')
            descriptor=dict(run_dir=str(run),classes=classes,reduction='sum' if name=='E01' else 'mean',training_plan_sha256=result['plan_sha256'])
            for key,path in paths.items():descriptor[key]=str(path);descriptor[key+'_sha256']=sha256(path)
            assert report['assessment_manifest_sha256']==f['splits']['assessment']['sha256']
            assert read(paths['manifest_audit'])['source_roles']==f['splits'];models[name]=descriptor
        folds.append(dict(fold=number,splits=f['splits'],models=models))
    archive=output.with_suffix('.source.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,strict_timestamps=False) as z:
        for name in spec['implementation_sha256']:z.write(ROOT/name,name)
        z.write(specification,specification.relative_to(ROOT).as_posix())
    plan=dict(spec,folds=folds,canonical_classes=sorted(folds[0]['models']['E01']['classes']),
              source_manifest=g03['source_manifest'],source_manifest_sha256=g03['source_manifest_sha256'],
              protocol_path=g03['protocol_path'],protocol_sha256=g03['protocol_path_sha256'],
              role_audit=g03['role_audit'],role_audit_sha256=g03['role_audit_sha256'],
              g03_plan=str(g03_path),g03_independent_check=str(proof_path),g03_summary=str(summary_path),
              specification=str(specification.resolve()),specification_sha256=sha256(specification),
              source_archive=str(archive.resolve()),source_archive_sha256=sha256(archive),osl_revision=g03['osl_revision'])
    output.write_text(json.dumps(plan,indent=2));checked_plan(output,sha256(output))
    print(json.dumps(dict(plan=str(output),plan_sha256=sha256(output),source_archive_sha256=sha256(archive)),indent=2))


def checked_plan(path,expected):
    assert sha256(path)==expected;p=read(path)
    assert p['experiment']=='G04' and p['weights']=={'E01':.5,'MEAN':.5}
    assert not p['training'] and not p['calibration'] and not p['learned_gate']
    for name,digest in p['implementation_sha256'].items():assert sha256(ROOT/name)==digest,name
    for key in ['source_manifest','protocol_path','source_archive','g03_plan','g03_independent_check','g03_summary','specification']:
        hashkey='protocol_sha256' if key=='protocol_path' else key+'_sha256'
        assert sha256(Path(p[key]))==p[hashkey],key
    read_g03(Path(p['g03_plan']))
    for fold in p['folds']:
        for role,entry in fold['splits'].items():assert sha256(Path(entry['path']))==entry['sha256']
        for descriptor in fold['models'].values():
            for key in ['checkpoint','config','checkpoint_config','previous_predictions','manifest_audit','result']:
                assert sha256(Path(descriptor[key]))==descriptor[key+'_sha256']
    return p


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--specification',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();freeze(a.specification.resolve(),a.output.resolve())
