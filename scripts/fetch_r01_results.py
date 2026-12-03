"""Back up the immutable R01 export through SSH, verify hashes, extract regular files."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'runs/r01-results-20261029'
REMOTE = '/data/fs201484/tg12829/sngar-runs/r01-results-20261029/'
SSH = ['ssh', '-4', '-o', 'HostName=193.170.79.21', '-o',
       'HostKeyAlias=musica.vie.asc.ac.at', '-o', 'BatchMode=yes', '-o',
       'ConnectTimeout=10', '-o', 'StrictHostKeyChecking=yes', 'musica.vie.asc.ac.at']


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    DEST.mkdir(exist_ok=True)
    manifest_path = DEST / 'export-manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        raw = subprocess.check_output(SSH + ['cat -- ' + REMOTE + 'export-manifest.json'])
        manifest = json.loads(raw)
        assert manifest['complete']
        with manifest_path.open('xb') as f:
            f.write(raw)
    assert manifest['archive_sha256'] == '6f0e584ed493a5018a9e2d6c93e78a2378559fe8852f95527e360134c09f48ed'
    archive = DEST / 'r01-native-results.tar.gz'
    if not archive.exists():
        partial = DEST / 'r01-native-results.tar.gz.part'
        with partial.open('xb') as f:
            proc = subprocess.Popen(SSH + ['cat -- ' + REMOTE + archive.name], stdout=f, stderr=subprocess.PIPE)
            _, err = proc.communicate(timeout=900)
        if proc.returncode:
            raise RuntimeError(err.decode(errors='replace'))
        assert digest(partial) == manifest['archive_sha256']
        assert partial.stat().st_size == manifest['archive_bytes']
        partial.rename(archive)
    assert digest(archive) == manifest['archive_sha256']
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers()
        assert len(members) == len(manifest['files'])
        assert {m.name for m in members} == set(manifest['files'])
        for member in members:
            assert member.isfile(), 'Reject nonregular archive member: ' + member.name
            target = DEST / member.name
            assert target.resolve().is_relative_to(DEST.resolve())
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, target.open('xb') as dst:
                    while block := src.read(1024 * 1024):
                        dst.write(block)
            assert digest(target) == manifest['files'][member.name], member.name
    proof = dict(passed=True, archive_sha256=digest(archive), files_verified=len(members),
                 archive_bytes=archive.stat().st_size, no_links=True, no_path_traversal=True)
    (DEST / 'backup-check.json').write_text(json.dumps(proof, indent=2))
    print(json.dumps(proof, indent=2), flush=True)


if __name__ == '__main__':
    main()
