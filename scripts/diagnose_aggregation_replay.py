"""Two fixed read-only inner replays of the failed G03 checkpoint; never resume training."""
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from aggregation_experiment import validate
from run_aggregation import infer
from prepare_tracking_run import sha256
from analyze_tracking_run import index_rows

RUN = Path('/data/fs201484/tg12829/sngar-runs/g03-mean-20261030-r2/full/fold-1-completed')
CHECKPOINT = RUN/'checkpoints/graph_conv/928374b5/best/best_epoch_86.pt'
WEIGHT_SHA = 'ab7fe2b7b2b8f61edd518d2c03bd271e210ecd9657f3e08ca3125d86725c4c1c'
HISTORY_SHA = 'd8280e42044787ce1e734aab720ef35fffdccca86beeefa2f3fe5bd3245874cc'


def differences(first, second):
    a, b = index_rows(first), index_rows(second); assert a.keys() == b.keys()
    changed = []; maximum = 0.; exceeds = []
    for sid in sorted(a):
        old, new = a[sid]['labels']['action'], b[sid]['labels']['action']
        delta = abs(old['confidence']-new['confidence']); maximum = max(maximum, delta)
        if old['label'] != new['label']: changed.append(sid)
        if delta > 1e-6: exceeds.append(dict(id=sid, first=old, second=new, absolute_confidence_delta=delta))
    return dict(ids=len(a), label_mismatches=len(changed), changed_ids=changed, max_confidence_difference=maximum,
                confidence_exceedances=exceeds, original_gate_passed=len(changed) == 0 and maximum <= 1e-6)


def main():
    from opensportslib.apis import ClassificationModel
    from opensportslib.core.utils.seed import set_reproducibility
    from gar_models.aggregation import build_model
    from gar_models.role_tables import RoleTables
    import torch_geometric
    audit, plan = validate(RUN)
    target = Path(plan['run_root'])/'replay-diagnosis-20261031'
    target.mkdir(exist_ok=False)
    assert sha256(CHECKPOINT) == WEIGHT_SHA
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    state = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    assert state['epoch'] == 86 and state['gar_model']['aggregation'] == 'mean'
    assert state['gar_model']['plan_sha256'] == audit['plan_sha256']
    history_path = CHECKPOINT.parent.parent/'86/predictions_valid_epoch_86.json'
    assert sha256(history_path) == HISTORY_SHA
    history = json.loads(history_path.read_text()); config = ClassificationModel(config=str(RUN/'config.yaml')).config
    tables = RoleTables(plan['role_audit'], plan['role_audit_sha256'])
    set_reproducibility(42); device = torch.device('cuda')
    model = build_model(config, device, 'mean').to(device); model.load_state_dict(state['state_dict'], strict=True); model.eval()
    checks = []; predictions = []
    for number in range(2):
        replay = infer(config, Path(audit['valid']['path']), tables, 'completed', model, state['gar_model']['classes'], device)
        (target/f'inner-replay-{number}.json').write_text(json.dumps(replay))
        checks.append(differences(history, replay)); predictions.append(replay)
    report = dict(complete=True, original_failure_preserved=True, fixed_diagnostic_passes=2,
                  checkpoint_sha256=sha256(CHECKPOINT), historical_sha256=sha256(history_path),
                  plan_sha256=audit['plan_sha256'], torch=str(torch.__version__), pyg=torch_geometric.__version__,
                  historical_vs_replays=checks, between_replays=differences(*predictions),
                  tolerance_unchanged=1e-6, training=False, outer_assessment_used=False,
                  official_validation_used=False, official_test_used=False,
                  automatic_recovery=False, source_sha256=sha256(Path(__file__)))
    assert sha256(CHECKPOINT) == WEIGHT_SHA and sha256(history_path) == HISTORY_SHA
    (target/'diagnosis.json').write_text(json.dumps(report, indent=2))
    compact = {k:v for k,v in report.items() if k not in ['historical_vs_replays', 'between_replays']}
    compact['historical_vs_replays'] = [{k:v for k,v in c.items() if k not in ['confidence_exceedances', 'changed_ids']} for c in checks]
    compact['between_replays'] = {k:v for k,v in report['between_replays'].items() if k not in ['confidence_exceedances', 'changed_ids']}
    print(json.dumps(compact, indent=2), flush=True)


if __name__ == '__main__': main()
