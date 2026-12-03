"""Hash-verified additive installation; never overwrite different prior bytes."""
import argparse
import hashlib
from pathlib import Path,PurePosixPath
import zipfile
ROOT=Path(__file__).resolve().parents[1]

def main(archive,expected,install):
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
    contents={}
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            p=PurePosixPath(info.filename)
            assert not p.is_absolute() and '..' not in p.parts and '\\' not in info.filename and not info.is_dir()
            assert p.parts[0] in ['scripts','tests','cluster','reports']
            assert info.filename not in contents
            dest=ROOT/str(p);assert dest.resolve().is_relative_to(ROOT.resolve())
            data=z.read(info)
            if dest.exists():assert dest.read_bytes()==data,info.filename
            contents[dest]=data
    if install:
        for path,data in contents.items():
            if path.exists():continue
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as f:f.write(data)
    print(f'{"Installed" if install else "Checked"} {len(contents)} additive files; prior different bytes never overwritten',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('sha256');p.add_argument('--install',action='store_true');a=p.parse_args();main(a.archive,a.sha256,a.install)
