"""Install and seal the single-assertion G08 technical execution correction."""
from pathlib import Path
import sys,json,hashlib,zipfile,subprocess
ROOT=Path('/home/tg12829/sngar');sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    archive=ROOT/'g08-repair-stage-20261103.zip';assert sha(archive)=='8c1990f78995ff9da90178b122f746dba85b1f3159ebd597d9e5a444e7d9d1c7'
    plan=ROOT/'reports/GNN/G08/plan-20261103.json';assert sha(plan)=='7013d6d4ad5ee8681890bf832e2893123843bb67f6dfa14c31e925d2a210c59e'
    p=json.loads(plan.read_text());folder=Path(p['run_root'])/'probe/s42-f0-uniform'
    for n,h in p['source_hashes'].items():assert sha(ROOT/n)==h,n
    names={'scripts/readout_execution.py','scripts/g08_scheduler_launch.py','cluster/readout_execution_r2.sbatch','cluster/readout_execution_cpu_r2.sbatch','tests/test_readout_launch.py'}
    assert not names.intersection(p['source_hashes'])
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())==names and len(z.namelist())==len(names)
        for n in names:assert not (ROOT/n).exists(),n
        for n in names:(ROOT/n).write_bytes(z.read(n))
    for n in names:
        if n.endswith('.py'):compile((ROOT/n).read_text(),str(ROOT/n),'exec')
        else:assert b'\r' not in (ROOT/n).read_bytes()
    log=ROOT/'reports/GNN/G08/native-launch-tests-20261103.txt'
    with log.open('x') as f:subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_readout_launch.py','-v'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    found=list(folder.glob('checkpoints/*/*/best/best_epoch_1.pt'));assert len(found)==1
    native=found[0];history=native.parent.parent/'1/predictions_valid_epoch_1.json';assert history.exists()
    proof=dict(plan_sha256=sha(plan),original_source_archive_sha256=p['source_archive_sha256'],original_probe_job='1903694',original_probe_elapsed_seconds=104,cancelled_original_gate='1903695',remaining_probe_seconds=796,full_fit_seconds_unchanged=10500,max_full_fits=6,max_parallel_gpus=2,max_total_gpu_hours=18,scientific_sources_unchanged=len(p['source_hashes']),sources={n:sha(ROOT/n) for n in sorted(names)},native_checkpoint=str(native),native_checkpoint_sha256=sha(native),inner_history=str(history),inner_history_sha256=sha(history),native_guard_tests_passed=4,correction='Only preselection guard checks recorded observations instead of as-yet-unselected state_dict; original native epoch selection and replay unchanged',training_repetition=False)
    manifest=ROOT/'reports/GNN/G08/technical-repair-20261103.json';assert not manifest.exists();manifest.write_text(json.dumps(proof,indent=2))
    import g08_scheduler_launch
    g08_scheduler_launch.start()
    for n,h in p['source_hashes'].items():assert sha(ROOT/n)==h,n
if __name__=='__main__':main()
