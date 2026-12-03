"""Fetch the complete immutable E02 archive, validate all paths and hashes."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'runs/e02-results-20261029-r2'
REMOTE = '/data/fs201484/tg12829/sngar-runs/e02-20261029-r2/export/'
SSH = ['ssh', '-4', '-o', 'HostName=193.170.79.21', '-o', 'HostKeyAlias=musica.vie.asc.ac.at',
       '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-o', 'StrictHostKeyChecking=yes', 'musica.vie.asc.ac.at']


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    DEST.mkdir(exist_ok=True)
    mpath = DEST / 'export-manifest.json'
    if not mpath.exists():
        raw = subprocess.check_output(SSH + ['cat -- ' + REMOTE + mpath.name])
        manifest = json.loads(raw)
        if not manifest['complete']:
            raise ValueError('Incomplete export')
        with mpath.open('xb') as f:
            f.write(raw)
    manifest = json.loads(mpath.read_text())
    plan_path = ROOT / 'reports/ENSEMBLE/plan-2026-10-29-r2.json'
    assert manifest['plan_sha256'] == sha(plan_path)
    archive = DEST / 'e02-results.tar.gz'
    if not archive.exists():
        partial = archive.with_suffix('.gz.part')
        with partial.open('xb') as f:
            r = subprocess.run(SSH + ['cat -- ' + REMOTE + archive.name], stdout=f, stderr=subprocess.PIPE, timeout=900)
        if r.returncode:
            raise RuntimeError(r.stderr.decode(errors='replace'))
        assert sha(partial) == manifest['archive_sha256'] and partial.stat().st_size == manifest['archive_bytes']
        partial.rename(archive)
    assert sha(archive) == manifest['archive_sha256']
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers()
        assert len(members) == len(manifest['files']) and {m.name for m in members} == set(manifest['files'])
        for member in members:
            target = DEST / member.name
            assert member.isfile() and target.resolve().is_relative_to(DEST.resolve())
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, target.open('xb') as dst:
                    while chunk := src.read(1024 * 1024):
                        dst.write(chunk)
            assert sha(target) == manifest['files'][member.name]
    assert sha(DEST / 'plan.json') == sha(plan_path)
    plan = json.loads(plan_path.read_text())
    for fold in plan['folds']:
        for name, descriptor in fold['models'].items():
            for key in ['checkpoint', 'checkpoint_config', 'config']:
                suffix = '.pt' if key == 'checkpoint' else '.yaml'
                assert sha(DEST / f'fold-{fold["fold"]}/{name}/{key}{suffix}') == descriptor[key + '_sha256']
    proof = dict(passed=True, archive_sha256=sha(archive), files=len(members), all_six_component_checkpoints_verified=True)
    (DEST / 'backup-check.json').write_text(json.dumps(proof, indent=2))
    print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    main()
