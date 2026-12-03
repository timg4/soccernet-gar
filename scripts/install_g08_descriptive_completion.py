"""Install final mutable G08 reports; protect science, repair and analysis sources."""
from pathlib import Path
import json,hashlib,zipfile
ROOT=Path('/home/tg12829/sngar')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def main():
    archive=ROOT/'g08-descriptive-completion-20261103.zip';assert sha(archive)=='51579058d06d6b4abef575e4cb0e13ebade286e631acef9504885161c9364d9e'
    p=read(ROOT/'reports/GNN/G08/plan-20261103.json');repair=read(ROOT/'reports/GNN/G08/technical-repair-20261103.json');analysis=read(ROOT/'reports/GNN/G08/DESCRIPTIVE/plan-20261103.json')
    frozen=dict(p['source_hashes']);frozen.update(repair['sources']);frozen.update(analysis['analysis_sources'])
    for n,h in frozen.items():assert sha(ROOT/n)==h,n
    allowed={'STATUS.md','EXPERIMENTE.md','ZUSAMMENARBEIT.md','reports/GNN/BILANZ_2026-11-03.md','scripts/check_readout_descriptive.py','scripts/report_readout_descriptive.py'}
    allowed.update('reports/GNN/G08/'+n for n in ['START.md','ACTIVE_EXECUTION.json','ERGEBNIS_BESCHREIBEND_2026-11-03.md','klassen-beschreibend-20261103.csv','ergebnis-beschreibend-20261103.png','ergebnis-beschreibend-20261103.svg','independent-descriptive-check-20261103.json','report-artifacts-descriptive-20261103.json','execution-descriptive-completion-20261103.json','DESCRIPTIVE/summary-descriptive.json'])
    assert not allowed.intersection(frozen)
    backup=ROOT/'reports/GNN/G08/descriptive-completion-before-update-20261103.zip';assert not backup.exists()
    with zipfile.ZipFile(archive) as z,zipfile.ZipFile(backup,'x',zipfile.ZIP_DEFLATED) as b:
        assert set(z.namelist())==allowed and len(z.namelist())==len(allowed)
        for n in sorted(allowed):
            target=ROOT/n;assert target.resolve().is_relative_to(ROOT.resolve())
            if target.exists():b.write(target,n)
        for n in sorted(allowed):
            target=ROOT/n;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(n));assert sha(target)==hashlib.sha256(z.read(n)).hexdigest()
    for n,h in frozen.items():assert sha(ROOT/n)==h,n
    print(json.dumps(dict(installed=len(allowed),science_sources_unchanged=len(p['source_hashes']),repair_sources_unchanged=len(repair['sources']),analysis_sources_unchanged=len(analysis['analysis_sources']),completion_archive_sha256=sha(archive))))
if __name__=='__main__':main()
