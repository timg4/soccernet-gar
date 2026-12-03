"""CPU integration on the same three inspected train clips; no fitting or scores."""
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gar_models.relations import TrackingWithRelations, pair_geometry
from gar_models.relation_data import RelationDataset, relation_collate
from prepare_tracking_run import sha256
from train_tracking import OSL_REVISION


COMMON = ('context_backbone.', 'context_neck.', 'head.',
          'relations.pair_encoder.', 'relations.projection.')


def common_state_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if name.startswith(COMMON):
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def check(config_path, structure_path, clips_path, osl_root, output):
    import opensportslib
    from opensportslib.apis import ClassificationModel
    from opensportslib.models.base.tracking import TrackingModel
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.core.utils.data import tracking_collate_fn

    torch.set_num_threads(1)
    if output.exists():
        raise ValueError('Refusing to overwrite integration evidence')
    if subprocess.check_output(['git', '-C', str(osl_root), 'rev-parse', 'HEAD'], text=True).strip() != OSL_REVISION:
        raise ValueError('Wrong reference revision')
    if subprocess.check_output(['git', '-C', str(osl_root), 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
        raise ValueError('Modified reference')
    if not Path(opensportslib.__file__).resolve().is_relative_to(osl_root):
        raise ValueError('Wrong reference import')
    # Extract only the existing official-train audit. No official-valid data.
    old = json.loads(structure_path.read_text())
    if not old['complete'] or old['errors']:
        raise ValueError('Incomplete previous structure audit')
    source_path = Path(old['manifests']['train']['path'])
    if sha256(source_path) != old['manifests']['train']['sha256']:
        raise ValueError('Changed official training source')
    stats = old['splits']['train']
    if stats['frame_counts'] != {'16': 62159}:
        raise ValueError('Unexpected source frame counts')
    for field in ('unknown_jerseys', 'duplicate_jerseys', 'nonfinite_coordinates', 'nonpositive_observed_time_gaps'):
        if stats['counts'].get(field, 0):
            raise ValueError('Unsafe identity/time routing: ' + field)
    routing = old['identity_alignments']['train']
    if len(routing) != stats['counts']['clips_with_identity_changes']:
        raise ValueError('Incomplete routing')
    bundle = json.loads(clips_path.read_text())
    selected = {'train_053719', 'train_014627', 'train_006878'}
    if {c['id'] for c in bundle['clips']} != selected:
        raise ValueError('Changed technical clips')
    source = json.loads(source_path.read_text())
    if source['hf_split'] != 'train':
        raise ValueError('Official train only')
    source['data'] = [r for r in source['data'] if r['id'] in selected]
    output.mkdir(parents=True)
    route_path = output / 'train-routing.json'
    route_path.write_text(json.dumps({'complete': True, 'source': old['manifests']['train'],
        'stats': stats, 'alignments': routing, 'source_audit_sha256': sha256(structure_path)}))
    tiny = output / 'three-train-clips.json'
    tiny.write_text(json.dumps(source))
    document = yaml.safe_load(config_path.read_text())
    document['SYSTEM']['device'] = 'cpu'
    document['SYSTEM']['gpu']['count'] = 0
    for key in ('save_dir', 'log_dir', 'work_dir'):
        document['SYSTEM']['paths'][key] = str(output / key)
    for role in ('train', 'valid', 'test'):
        document['DATA']['common']['splits'][role]['source_path'] = str(source_path.parent)
        document['DATA']['common']['splits'][role]['annotation_path'] = str(tiny)
    cfg = output / 'cpu.yaml'
    cfg.write_text(yaml.safe_dump(document))
    config = ClassificationModel(config=str(cfg)).config
    dataset = build_dataset(config, str(tiny), None, split='test')
    items = [dataset[i] for i in range(len(dataset))]
    if {item['id'] for item in items} != selected:
        raise ValueError('Incomplete technical clips')
    original = tracking_collate_fn(items)
    wrapped = RelationDataset(items, routing)
    batch = relation_collate([wrapped[i] for i in range(len(wrapped))])
    for key in ('x', 'edge_index', 'batch'):
        if not torch.equal(original[key], batch[key]):
            raise ValueError('Original graph changed: ' + key)
    dense = batch.get('trajectory_x', batch['x'].reshape(3, 16, 23, 8))
    mask = (dense[..., 2:5] == 1).any(-1)
    geometry, pairs = pair_geometry(dense, mask)
    by_id = {c['id']: c for c in bundle['clips']}
    for i, item in enumerate(items):
        ball = dense[i, :, 0]
        native = [next(o for o in f['objects'] if o['team'] == 'ball') for f in by_id[item['id']]['frames']]
        torch.testing.assert_close(ball[:, 0], torch.tensor([o['x']/85 for o in native]), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(ball[:, 1], torch.tensor([o['y']/50 for o in native]), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(ball[:, 7], torch.tensor([o['z']/30 for o in native]), atol=1e-6, rtol=1e-6)
    # Exercise the real normalized-config loader path before allocating a GPU.
    # This builds only the same three train clips; no optimizer is created.
    from run_relations import make_loader
    generator = torch.Generator().manual_seed(42)
    loader_checks = []
    for role in ('train', 'valid'):
        reference = build_dataset(config, str(tiny), None, split=role)
        loader = make_loader(reference, config, role, routing, generator, training=role == 'train')
        loaded = next(iter(loader))
        expected_batch = int(getattr(config.DATA.common.splits, role).dataloader.batch_size) if role == 'train' else 3
        if loaded['batch_size'] != expected_batch or loaded['x'].shape != (expected_batch*16*23, 8):
            raise ValueError('Loader does not preserve canonical batch shape')
        if not set(loaded['id']) <= selected:
            raise ValueError('Loader unexpectedly accessed another clip')
        loader_checks.append({'role': role, 'batch_size': loaded['batch_size'],
            'normalized_namespace_access': True, 'reference_features_8': True})
        del loader
    checks = []
    for mode in ('pointwise', 'temporal'):
        torch.manual_seed(42)
        model = TrackingWithRelations(TrackingModel(config, torch.device('cpu')), mode).eval()
        expected = model(batch)
        model(batch).square().mean().backward()
        gradients = [p.grad for p in model.relations.parameters()]
        if not all(g is not None and torch.isfinite(g).all() for g in gradients):
            raise ValueError('Missing/nonfinite relation gradients')
        if not all(g.abs().sum() > 0 for g in gradients):
            raise ValueError('Inactive relation layer')
        torch.manual_seed(42)
        reloaded = TrackingWithRelations(TrackingModel(config, torch.device('cpu')), mode).eval()
        reloaded.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(reloaded(batch), expected, rtol=0, atol=0)
        checks.append({'variant': mode, 'parameters': sum(p.numel() for p in model.parameters()),
            'common_state_sha256': common_state_hash(model), 'finite_nonzero_relation_gradients': True,
            'strict_state_reload_exact': True})
    if checks[0]['common_state_sha256'] != checks[1]['common_state_sha256']:
        raise ValueError('Common initialization differs')
    report = {'passed': True, 'training_performed': False, 'optimizer_steps': 0,
        'official_validation_used': False, 'official_test_used': False, 'reference_revision': OSL_REVISION,
        'clips': sorted(selected), 'original_graph_exact': True, 'native_ball_scaling_checked': True,
        'train_routing': str(route_path), 'train_routing_sha256': sha256(route_path),
        'variants': checks, 'loader_checks': loader_checks,
        'code_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in
            [ROOT/'gar_models/relations.py', ROOT/'gar_models/relation_data.py',
             ROOT/'scripts/run_relations.py', Path(__file__)]}}
    (output / 'integration-check.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'structure', 'clips', 'osl-root', 'output-dir'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    check(a.config.resolve(), a.structure.resolve(), a.clips.resolve(), a.osl_root.resolve(), a.output_dir.resolve())
