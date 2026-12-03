"""Back up complete G02 evidence, rejecting links and unsafe archive paths."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'runs/g02-results-20261029'
REMOTE='/data/fs201484/tg12829/sngar-runs/g02-roles-20261029-r1/results-20261029/'
SSH=['ssh','-4','-o','HostName=193.170.79.21','-o','HostKeyAlias=musica.vie.asc.ac.at','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','StrictHostKeyChecking=yes','musica.vie.asc.ac.at']


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    DEST.mkdir(exist_ok=True);mpath=DEST/'export-manifest.json'
    if not mpath.exists():
        raw=subprocess.check_output(SSH+['cat -- '+REMOTE+mpath.name]);manifest=json.loads(raw);assert manifest['complete']
        with mpath.open('xb') as f:f.write(raw)
    manifest=json.loads(mpath.read_text());assert manifest['plan_sha256']=='a0cc81f4d663f7528ca1795cffce7536b2aa75d0dc033dd3c5d15fb5cd47145f'
    archive=DEST/'g02-results.tar.gz'
    if not archive.exists():
        partial=archive.with_suffix('.gz.part')
        with partial.open('xb') as f:r=subprocess.run(SSH+['cat -- '+REMOTE+archive.name],stdout=f,stderr=subprocess.PIPE,timeout=900)
        if r.returncode:raise RuntimeError(r.stderr.decode(errors='replace'))
        assert sha(partial)==manifest['archive_sha256'] and partial.stat().st_size==manifest['archive_bytes'];partial.rename(archive)
    assert sha(archive)==manifest['archive_sha256']
    with tarfile.open(archive,'r:gz') as tar:
        members=tar.getmembers();assert len(members)==len(manifest['files']) and {m.name for m in members}==set(manifest['files'])
        for member in members:
            p=DEST/member.name;assert member.isfile() and p.resolve().is_relative_to(DEST.resolve())
            if not p.exists():
                p.parent.mkdir(parents=True,exist_ok=True)
                with tar.extractfile(member) as src,p.open('xb') as dst:
                    while block:=src.read(1024*1024):dst.write(block)
            assert sha(p)==manifest['files'][member.name],member.name
    proof=dict(passed=True,archive_sha256=sha(archive),files=len(members),regular_files_only=True,all_files_hash_verified=True)
    (DEST/'backup-check.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof,indent=2))


if __name__=='__main__':main()
