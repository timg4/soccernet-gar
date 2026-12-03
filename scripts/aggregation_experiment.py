"""G03 immutable preparation: six new MEAN fits, six frozen G02 SUM controls."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import zipfile
import yaml

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from prepare_tracking_run import sha256, read_manifest
from prepare_grouped_validation import validate_protocol, prepare_run
from prepare_relation_run import smoke_rows
from role_experiment import read_plan as read_parent_plan

VARIANTS = ('original', 'completed')
PARENT_SHA = 'a0cc81f4d663f7528ca1795cffce7536b2aa75d0dc033dd3c5d15fb5cd47145f'


def read_specification(path):
    spec = json.loads(path.read_text())
    assert spec['experiment'] == 'G03' and spec['aggregation'] == 'mean'
    assert spec['parent_plan_sha256'] == PARENT_SHA
    for name, expected in spec['implementation_sha256'].items():
        if sha256(ROOT/name) != expected:
            raise ValueError('Changed G03 source: ' + name)
    return spec


def read_plan(path):
    p = json.loads(path.read_text())
    assert p['experiment'] == 'G03' and p['variants'] == list(VARIANTS) and p['aggregation'] == 'mean'
    assert sha256(Path(p['specification'])) == p['specification_sha256']
    spec = read_specification(Path(p['specification']))
    assert spec['implementation_sha256'] == p['implementation_sha256']
    assert sha256(Path(p['parent_plan'])) == p['parent_plan_sha256'] == PARENT_SHA
    parent, protocol = read_parent_plan(Path(p['parent_plan']))
    for key in ['source_manifest_sha256', 'protocol_path_sha256', 'role_audit_sha256', 'initial_state_sha256', 'training_recipe']:
        assert p[key] == parent[key]
    for key in ['source_archive', 'integration']:
        assert sha256(Path(p[key])) == p[key+'_sha256']
    proof = json.loads(Path(p['integration']).read_text())
    assert proof['passed'] and not proof['training'] and proof['initial_state_sha256'] == p['initial_state_sha256']
    assert proof['specification_sha256'] == p['specification_sha256']
    for name, expected in p['control_artifacts_sha256'].items():
        if sha256(Path(name)) != expected:
            raise ValueError('Changed frozen SUM control: ' + name)
    return p, protocol


def freeze(specification, integration, output):
    if output.exists() or output.with_suffix('.source.zip').exists():
        raise ValueError('Never overwrite a frozen G03 plan')
    spec = read_specification(specification)
    proof = json.loads(integration.read_text())
    assert proof['passed'] and not proof['training'] and proof['specification_sha256'] == sha256(specification)
    parent_path = ROOT/'reports/GNN/G02/plan-2026-10-29.json'
    assert sha256(parent_path) == PARENT_SHA
    parent, _ = read_parent_plan(parent_path)
    assert proof['initial_state_sha256'] == parent['initial_state_sha256']
    assert proof['torch'] == '2.12.1+cu130' and proof['pyg'] == '2.8.1'
    controls = {}; control_runs = []
    for fold in range(3):
        for variant in VARIANTS:
            run = Path(parent['run_root'])/'full'/f'fold-{fold}-{variant}'
            result = json.loads((run/'result.json').read_text())
            assert result['complete'] and result['phase'] == 'full' and result['outer_assessment_performed']
            assert result['plan_sha256'] == PARENT_SHA and result['initial_state_sha256'] == parent['initial_state_sha256']
            assert result['replay']['passed'] and not result['official_validation_used'] and not result['official_test_used']
            checkpoint = Path(result['checkpoint']); assert sha256(checkpoint) == result['checkpoint_sha256']
            control_runs.append(dict(fold=fold, variant=variant, run_dir=str(run), checkpoint_sha256=result['checkpoint_sha256']))
            files = [run/name for name in ['result.json', 'started.json', 'manifest-audit.json', 'config.yaml',
                     'assessment/predictions.json', 'assessment/report.json', 'assessment/frozen-checkpoint.json',
                     'validation-replay/predictions.json', 'validation-replay/replay-check.json']]
            files.append(checkpoint)
            controls.update({str(p): sha256(p) for p in files})
    summary = Path(parent['run_root'])/'summary.json'; controls[str(summary)] = sha256(summary)
    output.parent.mkdir(parents=True, exist_ok=True)
    archive = output.with_suffix('.source.zip')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, strict_timestamps=False) as z:
        for name in spec['implementation_sha256']:
            z.write(ROOT/name, name)
        z.write(specification, specification.relative_to(ROOT).as_posix())
    plan = deepcopy(parent)
    plan.update(experiment='G03', date='2026-10-30', authorization=spec['authorization'], aggregation='mean',
                hypothesis=spec['hypothesis'], criterion=spec['criterion'], bootstrap=spec['bootstrap'],
                architecture=spec['architecture'], data=spec['data'], resources=spec['resources'], limitations=spec['limitations'],
                parent_plan=str(parent_path.resolve()), parent_plan_sha256=PARENT_SHA,
                specification=str(specification.resolve()), specification_sha256=sha256(specification),
                integration=str(integration.resolve()), integration_sha256=sha256(integration),
                source_archive=str(archive.resolve()), source_archive_sha256=sha256(archive),
                implementation_sha256=spec['implementation_sha256'], control_artifacts_sha256=controls,
                control_runs=control_runs, cells=spec['cells'], candidate_comparisons=spec['candidate_comparisons'],
                run_root=spec['run_root'], smoke=spec['smoke'])
    output.write_text(json.dumps(plan, indent=2))
    read_plan(output)
    print(json.dumps(dict(plan=str(output), plan_sha256=sha256(output), source_archive_sha256=sha256(archive)), indent=2))


def prepare(plan_path, fold, variant, phase):
    p, protocol = read_plan(plan_path)
    assert variant in VARIANTS and phase in ['smoke', 'full'] and fold in range(3)
    run = Path(p['run_root'])/phase/f'fold-{fold}-{variant}'
    a = prepare_run(Path(p['protocol_path']), fold, 'balanced_accuracy', run)
    a['source_roles'] = deepcopy(protocol['folds'][fold]['splits'])
    config = yaml.safe_load((run/'config.yaml').read_text())
    if phase == 'smoke':
        for role in ['train', 'valid']:
            d = json.loads(Path(a[role]['path']).read_text()); d['data'] = smoke_rows(d)
            target = run/f'smoke-{role}.json'; target.write_text(json.dumps(d)); _, a[role] = read_manifest(target)
            config['DATA']['common']['splits'][role]['annotation_path'] = str(target)
        config['TRAIN']['epochs'] = 1; config['TRAIN']['sampling']['samples_per_class'] = 32
        config['TRAIN']['checkpoint']['save_every'] = 1
    config['DATA']['common']['splits']['test'] = deepcopy(config['DATA']['common']['splits']['valid'])
    (run/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    a.update(experiment='G03', phase=phase, variant=variant, aggregation='mean', plan_path=str(plan_path.resolve()),
             plan_sha256=sha256(plan_path), config_sha256=sha256(run/'config.yaml'))
    (run/'manifest-audit.json').write_text(json.dumps(a, indent=2)); validate(run)
    return run


def validate(run):
    a = json.loads((run/'manifest-audit.json').read_text()); path = Path(a['plan_path'])
    assert sha256(path) == a['plan_sha256']
    p, protocol = read_plan(path)
    assert a['variant'] in VARIANTS and a['phase'] in ['smoke', 'full'] and a['experiment'] == 'G03' and a['aggregation'] == 'mean'
    assert a['source_roles'] == protocol['folds'][a['fold']]['splits']
    config_path = run/'config.yaml'; assert sha256(config_path) == a['config_sha256']
    c = yaml.safe_load(config_path.read_text()); ref = yaml.safe_load((ROOT/'configs/upstream_tracking.yaml').read_text())
    assert c['MODEL'] == ref['MODEL'] and c['DATA']['inputs'] == ref['DATA']['inputs']
    recipe = deepcopy(p['training_recipe'])
    if a['phase'] == 'smoke':
        recipe['epochs'] = 1; recipe['sampling']['samples_per_class'] = 32; recipe['checkpoint']['save_every'] = 1
    assert c['TRAIN'] == recipe and c['SYSTEM']['reproducibility']['seed'] == 42
    for role in ['train', 'valid']:
        _, actual = read_manifest(Path(a[role]['path'])); assert actual == a[role]
        split = c['DATA']['common']['splits'][role]
        assert split['annotation_path'] == a[role]['path'] and split['source_path'] == protocol['media_source']
        assert split['dataloader'] == ref['DATA']['common']['splits'][role]['dataloader']
        expected = json.loads(Path(a['source_roles'][role]['path']).read_text())['data']
        if a['phase'] == 'smoke': expected = smoke_rows({'data': expected})
        assert json.loads(Path(a[role]['path']).read_text())['data'] == expected
    assert c['DATA']['common']['splits']['test'] == c['DATA']['common']['splits']['valid']
    assert a['assessment']['path'] not in config_path.read_text()
    assert a['assessment'] == a['source_roles']['assessment'] and sha256(Path(a['assessment']['path'])) == a['assessment']['sha256']
    return a, p


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--specification', type=Path, required=True)
    parser.add_argument('--integration', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); freeze(args.specification.resolve(), args.integration.resolve(), args.output.resolve())
