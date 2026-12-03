"""Single final-pair freeze/start after native CPU integration; no historical edits."""
from pathlib import Path
import json,hashlib,zipfile,sys
ROOT=Path('/home/tg12829/sngar');sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    archive=ROOT/'g04-final-freeze-stage-20261103.zip';assert sha(archive)=='28717d1b8e0acbc13555175d9e4f9f80190a6440e4534e8bc522dcfb0e184867'
    report=ROOT/'reports/DELIVERY/G04';assert not (report/'plan-20261103.json').exists()
    old=json.loads((ROOT/'reports/GNN/G08/plan-20261103.json').read_text())['source_hashes'];old.update(json.loads((ROOT/'reports/GNN/G08/technical-repair-20261103.json').read_text())['sources']);old.update(json.loads((ROOT/'reports/GNN/G08/DESCRIPTIVE/plan-20261103.json').read_text())['analysis_sources'])
    for n,h in old.items():assert sha(ROOT/n)==h,n
    names={'scripts/final_g04.py','scripts/final_g04_infer.py','cluster/g04_final_gpu.sbatch','cluster/g04_final_cpu.sbatch','cluster/g04_final_finish.sbatch','reports/DELIVERY/G04/PROTOKOLL.md','reports/DELIVERY/G04/SUBMISSION_FORMAT_CHECK_2026-11-03.md'}
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())==names and len(z.namelist())==len(names) and not names.intersection(old)
        for n in names:assert not (ROOT/n).exists(),n
        for n in names:(ROOT/n).write_bytes(z.read(n))
    for n in names:
        if n.endswith('.py'):compile((ROOT/n).read_text(),str(ROOT/n),'exec')
        if n.endswith('.sbatch'):assert b'\r' not in (ROOT/n).read_bytes()
    integration=json.loads((report/'integration-cpu-20261103.json').read_text());assert integration['passed'] and all(v['first_adam_step_exact'] and v['gradient_tensors']==227 for v in integration['checks'])
    assert integration['source_sha256']==sha(ROOT/'scripts/check_g04_final_integration.py')
    for pattern,count in [('test_fixed_pair.py',3),('test_native_epoch_capture.py',2)]:
        text=(report/(pattern+'.native.txt')).read_text();assert f'Ran {count} tests' in text and '\nOK' in text
    (report/'native-preflight-20261103.json').write_text(json.dumps(dict(passed=True,historical_sources_unchanged=len(old),native_cpu_integration_passed=True,native_fusion_tests=3,native_original_loop_regressions=2,lf_launchers=True,training_jobs=1,seed=42,weights=[.5,.5],no_readout_parameters=True),indent=2))
    import final_g04
    final_g04.freeze()
    for n,h in old.items():assert sha(ROOT/n)==h,n
if __name__=='__main__':main()
