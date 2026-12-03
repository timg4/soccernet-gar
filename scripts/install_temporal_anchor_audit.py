"""Install only byte-verified new D10 files; existing different bytes are refused."""
from pathlib import Path,PurePosixPath
import hashlib,json,sys,zipfile
ROOT=Path('/home/tg12829/sngar')
def digest(b):return hashlib.sha256(b).hexdigest()
def main(archive,expected):
    path=Path(archive);assert digest(path.read_bytes())==expected
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read('deployment-manifest.json'));assert len(z.namelist())==len(set(z.namelist()))
        assert set(z.namelist())==set(manifest)|{'deployment-manifest.json'}
        targets=[]
        for name,h in manifest.items():
            pp=PurePosixPath(name);assert not pp.is_absolute() and '..' not in pp.parts and ':' not in name
            content=z.read(name);assert digest(content)==h;target=ROOT/name;assert target.resolve().is_relative_to(ROOT)
            if target.exists():assert target.is_file() and digest(target.read_bytes())==h,'Refusing to overwrite '+name
            targets.append((target,content))
        for target,content in targets:
            if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(content)
    print(json.dumps(dict(installed_or_verified=len(targets),all_existing_different_files_refused=True,training=False)),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
