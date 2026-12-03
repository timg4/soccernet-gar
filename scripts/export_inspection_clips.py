"""Export a small, explicitly diagnostic set of real train-only OOF examples.

No training, checkpoint selection or test/official-valid access. Coordinates
are raw observations; missing entries stay missing. Selection is by fixed
error categories and deterministic ID hashing, not a representative sample.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from analyze_tracking_run import index_rows
from prepare_tracking_run import sha256
from prepare_grouped_validation import validate_protocol


def coordinate(value):
    if value is None:
        return None
    number = float(value)
    return round(number, 3) if math.isfinite(number) else None


def entities(raw, team):
    records = json.loads(raw) if isinstance(raw, str) else (raw or [])
    result = []
    for number, record in enumerate(records):
        x, y = coordinate(record.get('x')), coordinate(record.get('y'))
        if x is None or y is None:
            continue
        jersey = str(record.get('jerseyNum', number))
        item = {'id': f'{team}:{jersey}', 'team': team, 'number': jersey, 'x': x, 'y': y,
                'visibility': record.get('visibility', 'UNKNOWN'), 'confidence': record.get('confidence')}
        if team == 'ball':
            item.update(id='ball', number='', z=coordinate(record.get('z')))
        result.append(item)
    return result


def read_frames(path):
    import pyarrow.parquet as pq
    raw = pq.ParquetFile(path).read(columns=['videoTimeMs', 'frameNum', 'balls', 'homePlayers', 'awayPlayers'],
                                    use_threads=False).to_pylist()
    frames = []
    for row in raw:
        frames.append({'time_ms': coordinate(row['videoTimeMs']), 'frame_num': row['frameNum'],
                       'objects': entities(row['balls'], 'ball') + entities(row['homePlayers'], 'home')
                                  + entities(row['awayPlayers'], 'away')})
    return frames


def export(protocol_path: Path, ledger: Path, output: Path):
    if output.exists():
        raise ValueError('Inspection export already exists')
    protocol = validate_protocol(protocol_path)
    source_path = Path(protocol['source']['path'])
    source = index_rows(json.loads(source_path.read_text()))
    predictions = {v: {} for v in protocol['variants']}
    provenance = {}
    for line in ledger.read_text().splitlines():
        run = Path(line)
        audit = json.loads((run / 'manifest-audit.json').read_text())
        if audit['protocol_sha256'] != sha256(protocol_path):
            raise ValueError('Different OOF protocol')
        report = json.loads((run / 'assessment/report.json').read_text())
        if not report['inner_replay_passed'] or report['official_test_used'] or report['official_validation_used']:
            raise ValueError('Invalid prediction provenance')
        mode = audit['selection_monitor']
        pred = index_rows(json.loads((run / 'assessment/predictions.json').read_text()))
        if pred.keys() & predictions[mode].keys():
            raise ValueError('Duplicate OOF IDs')
        predictions[mode].update(pred)
        for sid in pred:
            provenance[sid] = audit['fold']
    if any(p.keys() != source.keys() for p in predictions.values()):
        raise ValueError('Incomplete OOF prediction set')
    def truth(sid): return source[sid]['labels']['action']['label']
    def guess(sid, mode): return predictions[mode][sid]['labels']['action']['label']
    def both(sid, label): return guess(sid, 'loss') == guess(sid, 'balanced_accuracy') == label
    rules = [
        ('Einstieg', lambda s: truth(s) == 'PASS' and both(s, 'PASS')),
        ('Vergleich A', lambda s: truth(s) == 'PLAYER SUCCESSFUL TACKLE' and guess(s, 'balanced_accuracy') == truth(s) and guess(s, 'loss') == 'PASS'),
        ('Vergleich B', lambda s: truth(s) == 'PASS' and guess(s, 'loss') == 'PASS' and guess(s, 'balanced_accuracy') == 'PLAYER SUCCESSFUL TACKLE'),
        ('Gemeinsamer Fehler', lambda s: truth(s) == 'PLAYER SUCCESSFUL TACKLE' and both(s, 'PASS')),
        ('Vergleich C', lambda s: truth(s) == 'SHOT' and guess(s, 'balanced_accuracy') == 'SHOT' and guess(s, 'loss') != 'SHOT'),
        ('Vergleich D', lambda s: truth(s) == 'HEADER' and guess(s, 'loss') == 'HEADER' and guess(s, 'balanced_accuracy') != 'HEADER'),
        ('Seltener Fall A', lambda s: truth(s) == 'GOAL' and all(guess(s, m) != 'GOAL' for m in predictions)),
        ('Seltener Fall B', lambda s: truth(s) == 'HIGH PASS' and all(guess(s, m) != 'HIGH PASS' for m in predictions)),
    ]
    selected, used = [], set()
    def pack(sid, title, frames, path):
        return {'id': sid, 'title': title, 'game_id': str(source[sid]['metadata']['game_id']),
                'fold': provenance[sid], 'truth': truth(sid), 'frames': frames,
                'predictions': {m: predictions[m][sid]['labels']['action'] for m in predictions},
                'media_sha256': sha256(path), 'input_file': source[sid]['inputs'][0]['path']}
    for title, rule in rules:
        candidates = sorted((s for s in source if s not in used and rule(s)),
                            key=lambda s: hashlib.sha256(('20261026:' + s).encode()).hexdigest())
        for sid in candidates:
            path = (source_path.parent / source[sid]['inputs'][0]['path']).resolve()
            if not path.is_relative_to(source_path.parent):
                raise ValueError('Media path leaves the training split')
            frames = read_frames(path)
            # The main examples need sufficient geometry to inspect; export
            # quality filtering is disclosed and never used to estimate scores.
            complete = sum(any(p['team'] == 'ball' for p in f['objects']) and len(f['objects']) >= 20 for f in frames)
            if len(frames) == 16 and complete >= 12:
                selected.append(pack(sid, title, frames, path)); used.add(sid); break
        else:
            raise ValueError(f'No inspectable example for {title}')
    # An explicitly known missing-input case, never silently rendered at (0,0).
    sid = 'train_000000'
    if sid in source and sid not in used:
        path = (source_path.parent / source[sid]['inputs'][0]['path']).resolve()
        frames = read_frames(path)
        if not any(f['objects'] for f in frames):
            selected.append(pack(sid, 'Datenprüfung', frames, path))
    result = {'version': 2, 'purpose': 'joint qualitative diagnosis; selected cases are not representative',
              'source_split': 'official train only', 'source_manifest_sha256': protocol['source']['sha256'],
              'protocol_sha256': sha256(protocol_path), 'selection_seed': 20261026,
              'selection': 'fixed error categories, ID hash ordering, >=12 frames with ball and >=20 objects; plus known all-missing case',
              'tracking': 'raw balls/homePlayers/awayPlayers; source visibility/confidence preserved; no smoothed coordinates, no interpolation',
              'prediction_scope': 'out-of-fold; each example excluded from training and checkpoint selection for its predicting model',
              'pitch_lines': 'schematic 105 x 68 reference; actual pitch dimensions are not supplied by these clips',
              'official_validation_used': False, 'official_test_used': False,
              'exporter_sha256': sha256(Path(__file__)), 'clips': selected}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    print(json.dumps({'output': str(output), 'bytes': output.stat().st_size,
                      'clips': [{'id': c['id'], 'title': c['title']} for c in selected]}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--ledger', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    export(a.protocol, a.ledger, a.output)
