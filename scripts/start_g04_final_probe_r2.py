from pathlib import Path
import sys,json,hashlib,zipfile
ROOT=Path('/home/tg12829/sngar');sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    import final_g04 as m
    p=m.load();assert not (m.RUN/'probe/started.json').exists() and not (m.RUN/'full-claim.json').exists()
    a=ROOT/'g04-final-probe-r2-stage-20261103.zip';assert sha(a)=='30e92f7ae7cda453ac901d9111b5279049789c741ffdf832d747ead9cac0ef08'
    names={'scripts/g04_deterministic_check.py','scripts/g04_final_probe_launch.py','cluster/g04_final_probe_r2.sbatch'}
    assert not names.intersection(p['sources'])
    with zipfile.ZipFile(a) as z:
        assert set(z.namelist())==names and len(z.namelist())==len(names)
        for n in names:assert not (ROOT/n).exists(),n
        for n in names:(ROOT/n).write_bytes(z.read(n))
    for n in names:
        if n.endswith('.py'):compile((ROOT/n).read_text(),str(ROOT/n),'exec')
        else:assert b'\r' not in (ROOT/n).read_bytes()
    proof=dict(plan_sha256=sha(m.PLAN),source_archive_sha256=p['source_archive_sha256'],original_probe_job='1905953',cancelled_original_gate='1905954',original_probe_seconds=20,remaining_probe_seconds=880,training_started=False,scientific_source_changes=False,tolerance_changes=False,scope='Exact CUDA comparison in isolated deterministic child process; original unmodified probe/full training runs outside this context',sources={n:sha(ROOT/n) for n in sorted(names)})
    target=m.REPORT/'technical-probe-launch-20261103.json';assert not target.exists();m.write(target,proof)
    import g04_final_probe_launch
    g04_final_probe_launch.start()
if __name__=='__main__':main()
