"""User-requested original TRAIN video for the existing D09 scene 2 only."""
from pathlib import Path
import hashlib
import json
import zipfile

from fetch_inspection_video import fetch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/d09-scene2-video-20261109'
SID = 'train_016749'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert not OUT.exists(), 'Preserve any earlier retrieval; inspect it instead.'
    script = ROOT / 'scripts/fetch_inspection_video.py'
    assert sha(script) == '586f2b28d61534794485ec3dacf0ab045fad047beb308e2e96067b355ae1f22f'
    plan = json.loads((ROOT / 'reports/GNN/G04/plan-20261031.json').read_text())
    source = Path(plan['source_manifest'])
    assert sha(source) == plan['source_manifest_sha256'] == '21f4696bf1d0ccc94457c2559de83befe2261b12fb8113fd690217f7f7c661ea'
    raw_path = ROOT / 'runs/d09-inspection-20261109/native-rows.json'
    assert sha(raw_path) == '41e0c911c49da4f96b3c3d15024956358e0f6905763db0ef1ed68c5478fb56a2'
    raw = json.loads(raw_path.read_text())
    clip = next(c for c in raw['clips'] if c['id'] == SID)
    assert clip['game_id'] == '10513' and len(clip['source_rows']) == 16
    adapter = OUT.parent / 'd09-scene2-video-input-20261109.json'
    assert not adapter.exists()
    adapter.write_text(json.dumps({'clips': [{'id': SID, 'frames': [
        {'time_ms': r['videoTimeMs']} for r in clip['source_rows']]}]}), encoding='utf-8')
    fetch(OUT, source, adapter, SID)
    report = json.loads((OUT / 'video-check.json').read_text())
    assert report['absolute_source_clock_within_one_frame'], 'Stop before presenting uncertain alignment.'
    receipt = {'clip_id': SID, 'game_id': '10513',
               'user_requested_video_comparison': True,
               'source_manifest_sha256': sha(source), 'tracking_projection_sha256': sha(raw_path),
               'adapter_sha256': sha(adapter), 'wrapper_sha256': sha(Path(__file__)),
               'original_fetcher_sha256': sha(script),
               'files': {p.name: sha(p) for p in sorted(OUT.iterdir()) if p.is_file()},
               'new_training': False, 'new_inference': False,
               'official_validation_used': False, 'official_test_used': False,
               'source_labels_unchanged': True,
               'limits': 'Publisher pairing and source clocks checked; visual contact/geometry require joint review.'}
    (OUT / 'retrieval-receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    archive = OUT.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.iterdir()):
            if p.is_file():
                z.write(p, p.name)
    print(json.dumps({'archive': str(archive), 'sha256': sha(archive), 'bytes': archive.stat().st_size}))


if __name__ == '__main__':
    main()
