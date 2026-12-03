"""Install mutable completion reports only; verify frozen sources before/after."""
from pathlib import Path
import json,hashlib,zipfile
ROOT=Path('/home/tg12829/sngar')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    archive=ROOT/'g07-completion-20261102.zip'
    assert sha(archive)=='812db8bd14bdae093b37134908e852db8a610fbb33a2574e0e29273452406846'
    p=json.loads((ROOT/'reports/GNN/G07/plan-20261102.json').read_text())
    rp=json.loads((ROOT/'reports/GNN/G07/RECOVERY/plan-20261102.json').read_text())
    frozen=dict(p['source_hashes']);frozen.update(rp['sources'])
    for n,h in frozen.items():assert sha(ROOT/n)==h,n
    allowed={'STATUS.md','EXPERIMENTE.md','scripts/export_opponent_results.py','scripts/check_opponent_results.py','scripts/report_opponent_results.py'}
    allowed.update('reports/GNN/G07/'+n for n in ['START.md','ACTIVE_EXECUTION.json','SICHERUNGSBEFUND_2026-11-02.md','ERGEBNIS_2026-11-02.md','klassen-20261102.csv','ergebnis-20261102.png','ergebnis-20261102.svg','independent-check-20261102.json','report-artifacts-20261102.json','execution-completion-20261102.json','RECOVERY/ACTIVE_EXECUTION.json'])
    assert not allowed.intersection(frozen)
    backup=ROOT/'reports/GNN/G07/completion-before-update-20261102.zip'
    assert not backup.exists()
    with zipfile.ZipFile(archive) as z,zipfile.ZipFile(backup,'x',zipfile.ZIP_DEFLATED) as b:
        assert set(z.namelist())==allowed and len(z.namelist())==len(allowed)
        for n in sorted(allowed):
            target=ROOT/n;assert target.resolve().is_relative_to(ROOT.resolve())
            if target.exists():b.write(target,n)
        for n in sorted(allowed):
            target=ROOT/n;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(n))
            assert sha(target)==hashlib.sha256(z.read(n)).hexdigest()
    for n,h in frozen.items():assert sha(ROOT/n)==h,n
    print(json.dumps(dict(installed=len(allowed),frozen_sources_unchanged=len(frozen),completion_archive_sha256=sha(archive))))
if __name__=='__main__':main()
