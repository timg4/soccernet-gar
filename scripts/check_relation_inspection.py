"""Reopen the three original TRAIN parquets and compare every exported observation."""
import hashlib
import json
import math
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def main():
    base = Path('/data/fs201484/tg12829/sngar-runs/r01-results-20261029')
    payload_path = base / 'inspection-clips.json'
    payload = json.loads(payload_path.read_text())
    plan = json.loads((ROOT / 'reports/RELATIONEN/plan-2026-10-27-r3.json').read_text())
    source_root = Path(plan['train_manifest_path']).parent.resolve()
    checks = []
    for clip in payload['clips']:
        path = (source_root / clip['input_file']).resolve()
        assert path.is_relative_to(source_root)
        with path.open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == clip['media_sha256']
        raw = pq.read_table(path, columns=['frameNum', 'videoTimeMs', 'balls', 'homePlayers', 'awayPlayers']).to_pylist()
        assert len(raw) == len(clip['frames']) == 16
        count = 0
        for original, saved in zip(raw, clip['frames']):
            assert original['frameNum'] == saved['frame_num'] and original['videoTimeMs'] == saved['time_ms']
            indexed = {}
            for team, column in [('home', 'homePlayers'), ('away', 'awayPlayers'), ('ball', 'balls')]:
                entries = original[column]
                entries = json.loads(entries) if isinstance(entries, str) else (entries or [])
                entries = entries[:1] if team == 'ball' else sorted(entries, key=lambda e: int(e.get('jerseyNum', 0)))[:11]
                for obj in entries:
                    xy = [obj.get('x'), obj.get('y')]
                    if any(x is None for x in xy) or not all(math.isfinite(float(x)) for x in xy):
                        continue
                    key = 'ball' if team == 'ball' else f'{team}:{obj.get("jerseyNum", "")}'
                    assert key not in indexed
                    indexed[key] = (team, obj)
            assert len(saved['objects']) == len(indexed)
            assert {o['id'] for o in saved['objects']} == set(indexed)
            for observation in saved['objects']:
                team, original_obj = indexed[observation['id']]
                assert observation['team'] == team
                assert observation['x'] == original_obj['x'] and observation['y'] == original_obj['y']
                assert observation['visibility'] == original_obj.get('visibility', 'UNKNOWN')
                assert observation['confidence'] == original_obj.get('confidence')
                if team == 'ball':
                    assert observation['z'] == original_obj.get('z')
                else:
                    assert observation['number'] == str(original_obj.get('jerseyNum', ''))
                count += 1
        checks.append(dict(id=clip['id'], frames=16, observations=count, coordinates_clocks_flags_missingness_equal=True))
    proof = dict(passed=True, source_split='train', clips=checks,
                 inspection_sha256=hashlib.sha256(payload_path.read_bytes()).hexdigest(),
                 checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 new_videos=False, official_validation_used=False, official_test_used=False)
    (base / 'inspection-source-check.json').write_text(json.dumps(proof, indent=2))
    print(json.dumps(proof, indent=2), flush=True)


if __name__ == '__main__':
    main()
