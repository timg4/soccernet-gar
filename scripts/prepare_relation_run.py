"""Prepare R01 from a frozen plan; retain the original G01 game roles."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import yaml

from prepare_tracking_run import CLASSES, PROJECT_ROOT, read_manifest, sha256
from prepare_grouped_validation import prepare_run, validate_protocol

FACTORY = 'gar_models.relations.TrackingWithRelations'
VARIANTS = ('pointwise', 'temporal')


def validate_routing_source(routing, source):
    actual, expected = deepcopy(routing['source']), deepcopy(source)
    actual['path'] = str(Path(actual['path']).resolve())
    expected['path'] = str(Path(expected['path']).resolve())
    if not routing['complete'] or actual != expected:
        raise ValueError('Routing source mismatch')


def smoke_rows(document):
    selected = []
    for label in sorted(CLASSES):
        rows = [r for r in document['data'] if r['labels']['action']['label'] == label]
        selected.extend(sorted(rows, key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())[:8])
    return selected


def read_plan(path):
    plan = json.loads(path.read_text())
    if plan['experiment'] != 'R01' or plan['variants'] != list(VARIANTS) or plan['model_seed'] != 42:
        raise ValueError('Wrong experiment/variants/seed')
    for relative, expected in plan['implementation_sha256'].items():
        if sha256(PROJECT_ROOT / relative) != expected:
            raise ValueError('Frozen implementation changed: ' + relative)
    protocol_path = Path(plan['grouped_protocol_path'])
    if sha256(protocol_path) != plan['grouped_protocol_sha256']:
        raise ValueError('Changed G01 protocol')
    protocol = validate_protocol(protocol_path)
    if protocol['source']['sha256'] != plan['train_manifest_sha256'] or protocol['source']['path'] != plan['train_manifest_path']:
        raise ValueError('Changed official train source')
    routing_path = Path(plan['routing_path'])
    if sha256(routing_path) != plan['routing_sha256']:
        raise ValueError('Changed identity routing')
    routing = json.loads(routing_path.read_text())
    validate_routing_source(routing, protocol['source'])
    proof_path = Path(plan['integration_path'])
    if sha256(proof_path) != plan['integration_sha256']:
        raise ValueError('Changed integration proof')
    proof = json.loads(proof_path.read_text())
    if not proof['passed'] or proof['train_routing_sha256'] != plan['routing_sha256'] or proof['training_performed']:
        raise ValueError('Invalid integration proof')
    if {r['variant']: r['parameters'] for r in proof['variants']} != plan['parameters']:
        raise ValueError('Different parameter budget')
    for relative, expected in proof['code_sha256'].items():
        if plan['implementation_sha256'].get(relative) != expected:
            raise ValueError('Integration checked different source')
    return plan, protocol


def validate_smoke(path, plan_path):
    proof = json.loads(path.read_text())
    if not proof['passed'] or proof['plan_sha256'] != sha256(plan_path) or not proof['common_initialization_equal']:
        raise ValueError('Missing matching smoke proof')
    plan = json.loads(plan_path.read_text())
    if {c['variant'] for c in proof['checks']} != set(VARIANTS) or len(proof['checks']) != 2:
        raise ValueError('Need both smoke variants')
    for check in proof['checks']:
        if check['parameters'] != plan['parameters'][check['variant']] or check['label_mismatches'] or check['max_confidence_difference'] > 1e-6:
            raise ValueError('Smoke architecture/replay failed')
        for key in ('result', 'checkpoint'):
            if sha256(Path(check[key + '_path'])) != check[key + '_sha256']:
                raise ValueError('Smoke artifact changed')
    return proof


def prepare_r01(plan_path, fold, variant, phase, run, smoke_proof=None):
    if variant not in VARIANTS or phase not in ('smoke', 'full'):
        raise ValueError('Unknown variant/phase')
    plan, protocol = read_plan(plan_path)
    if phase == 'full':
        if smoke_proof is None:
            raise ValueError('Full runs need both GPU smokes')
        validate_smoke(smoke_proof, plan_path)
    audit = prepare_run(Path(plan['grouped_protocol_path']), fold, 'balanced_accuracy', run)
    audit['source_roles'] = {role: deepcopy(audit[role]) for role in ('train', 'valid', 'assessment')}
    if phase == 'smoke':
        for role, report in audit['source_roles'].items():
            document = json.loads(Path(report['path']).read_text())
            document['data'] = smoke_rows(document)
            document['r01_role'] = 'functional smoke only'
            path = run / 'smoke-inputs' / role / f'{role}.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(document))
            _, audit[role] = read_manifest(path)
    path = run / 'config.yaml'
    config = yaml.safe_load(path.read_text())
    config['MODEL']['components']['tracking_encoder']['source']['name'] = 'gar_relations'
    for role in ('train', 'valid'):
        config['DATA']['common']['splits'][role]['annotation_path'] = audit[role]['path']
    config['DATA']['common']['splits']['test'] = deepcopy(config['DATA']['common']['splits']['valid'])
    if phase == 'smoke':
        config['TRAIN']['epochs'] = 1
        config['TRAIN']['sampling']['samples_per_class'] = 32
        config['TRAIN']['checkpoint']['save_every'] = 1
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    audit.update(phase='r01_' + phase, experiment='R01', variant=variant, factory=FACTORY,
        plan_path=str(plan_path.resolve()), plan_sha256=sha256(plan_path), config_sha256=sha256(path),
        implementation_sha256=plan['implementation_sha256'], routing_path=plan['routing_path'],
        routing_sha256=plan['routing_sha256'],
        smoke_proof_path=str(smoke_proof.resolve()) if smoke_proof else None,
        smoke_proof_sha256=sha256(smoke_proof) if smoke_proof else None)
    (run / 'manifest-audit.json').write_text(json.dumps(audit, indent=2))
    validate_r01(run)
    return audit


def validate_r01(run):
    audit = json.loads((run / 'manifest-audit.json').read_text())
    if audit['factory'] != FACTORY or audit['variant'] not in VARIANTS or audit['phase'] not in ('r01_smoke', 'r01_full'):
        raise ValueError('Unexpected R01 role')
    plan_path = Path(audit['plan_path'])
    if sha256(plan_path) != audit['plan_sha256']:
        raise ValueError('Changed R01 plan')
    plan, protocol = read_plan(plan_path)
    for key in ('implementation_sha256', 'routing_path', 'routing_sha256'):
        if audit[key] != plan[key]:
            raise ValueError('Changed R01 source: ' + key)
    if audit['protocol_sha256'] != plan['grouped_protocol_sha256'] or audit['seed'] != plan['model_seed']:
        raise ValueError('Different grouping/seed')
    expected = protocol['folds'][audit['fold']]['splits']
    if audit['source_roles'] != expected:
        raise ValueError('Changed fixed fold roles')
    for role in ('train', 'valid', 'assessment'):
        _, actual = read_manifest(Path(audit[role]['path']))
        if actual != audit[role]:
            raise ValueError('Changed manifest')
        if audit['phase'] == 'r01_full':
            if actual != expected[role]:
                raise ValueError('Full run omitted fixed examples')
        elif json.loads(Path(actual['path']).read_text())['data'] != smoke_rows(json.loads(Path(expected[role]['path']).read_text())):
            raise ValueError('Different functional subset')
    config_path = run / 'config.yaml'
    if sha256(config_path) != audit['config_sha256']:
        raise ValueError('Changed config')
    config = yaml.safe_load(config_path.read_text())
    common = config['DATA']['common']
    if common['data_root'] != protocol['data_root']:
        raise ValueError('Different data root')
    for role in ('train', 'valid'):
        if common['splits'][role]['annotation_path'] != audit[role]['path'] or common['splits'][role]['source_path'] != protocol['media_source']:
            raise ValueError('Training input leaves official train/fixed inner roles')
    if common['splits']['test'] != common['splits']['valid'] or audit['assessment']['path'] in config_path.read_text():
        raise ValueError('Outer examples leaked into training config')
    reference = yaml.safe_load((PROJECT_ROOT / 'configs/upstream_tracking.yaml').read_text())
    for role in ('train', 'valid'):
        if common['splits'][role]['dataloader'] != reference['DATA']['common']['splits'][role]['dataloader']:
            raise ValueError('Changed loader recipe')
    model = deepcopy(reference['MODEL'])
    model['components']['tracking_encoder']['source']['name'] = 'gar_relations'
    if config['MODEL'] != model or config['DATA']['inputs'] != reference['DATA']['inputs']:
        raise ValueError('Changed raw features/model recipe')
    recipe = deepcopy(plan['training_recipe'])
    if audit['phase'] == 'r01_smoke':
        recipe['epochs'] = 1
        recipe['sampling']['samples_per_class'] = 32
        recipe['checkpoint']['save_every'] = 1
    if config['TRAIN'] != recipe or config['SYSTEM']['reproducibility']['seed'] != 42:
        raise ValueError('Changed training recipe')
    if audit['phase'] == 'r01_full':
        proof = Path(audit['smoke_proof_path'])
        if sha256(proof) != audit['smoke_proof_sha256']:
            raise ValueError('Smoke proof changed')
        validate_smoke(proof, plan_path)
    return audit, plan


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--fold', type=int, choices=range(3), required=True)
    p.add_argument('--variant', choices=VARIANTS, required=True)
    p.add_argument('--phase', choices=['smoke', 'full'], required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--smoke-proof', type=Path)
    a = p.parse_args()
    result = prepare_r01(a.plan.resolve(), a.fold, a.variant, a.phase, a.run_dir.resolve(), a.smoke_proof)
    print(json.dumps({k: result[k] for k in ['phase', 'variant', 'fold', 'plan_sha256']}))
