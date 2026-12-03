"""Archive a completed E02 run and all six fixed component checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True); p.add_argument('--run-dir', type=Path, required=True)
    a = p.parse_args(); plan = json.loads(a.plan.read_text())
    run = a.run_dir.resolve(); summary = json.loads((run / 'summary.json').read_text())
    if not summary['complete'] or summary['plan_sha256'] != sha(a.plan):
        raise ValueError('Complete frozen comparison required')
    target = run / 'export'; target.mkdir(exist_ok=False)
    files = {}; archive = target / 'e02-results.tar.gz'
    with tarfile.open(archive, 'w:gz', dereference=True) as tar:
        def add(path, name):
            path = Path(path)
            if name in files or not path.is_file():
                raise ValueError('Missing or duplicate export file')
            files[name] = sha(path); tar.add(path, arcname=name, recursive=False)
        add(a.plan, 'plan.json'); add(run / 'summary.json', 'summary.json')
        add(plan['source_archive'], 'source.zip')
        for f in plan['folds']:
            folder = run / f'fold-{f["fold"]}'
            for rel in ['result.json', 'started.json', 'probabilities.npz', 'inference.yaml', 'inputs.json']:
                add(folder / rel, f'fold-{f["fold"]}/{rel}')
            for name, component in f['models'].items():
                for key in ['checkpoint', 'checkpoint_config', 'config']:
                    if sha(Path(component[key])) != component[key + '_sha256']:
                        raise ValueError('Changed selected component')
                    suffix = '.pt' if key == 'checkpoint' else '.yaml'
                    add(component[key], f'fold-{f["fold"]}/{name}/{key}{suffix}')
    manifest = dict(complete=True, archive_sha256=sha(archive), archive_bytes=archive.stat().st_size,
                    files=files, plan_sha256=sha(a.plan), exporter_sha256=sha(Path(__file__)))
    (target / 'export-manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(dict(complete=True, archive_sha256=manifest['archive_sha256'],
                         archive_bytes=manifest['archive_bytes'], files=len(files)), indent=2))


if __name__ == '__main__':
    main()
