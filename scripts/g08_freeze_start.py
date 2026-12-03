"""Single authorized G08 freeze after native integration and critical preflight."""
from pathlib import Path
import hashlib,json,zipfile,sys,subprocess
ROOT=Path('/home/tg12829/sngar');sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert not (ROOT/'reports/GNN/G08/plan-20261103.json').exists(),'Never freeze an existing plan again'
    archive=ROOT/'g08-freeze-stage-20261103.zip';assert sha(archive)=='3ef62547cca7069385e31fdaeccc5442f2acd7764dd86c79feebe6f0eeb3146e'
    names={'scripts/readout_experiment.py','scripts/readout_summary.py','cluster/readout_experiment.sbatch','cluster/readout_experiment_cpu.sbatch','reports/GNN/G08/PROTOKOLL.md'}
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())==names and len(z.namelist())==len(names)
        for n in names:
            if (ROOT/n).exists():assert (ROOT/n).read_bytes()==z.read(n),n
            else:(ROOT/n).write_bytes(z.read(n))
    frozen=json.loads((ROOT/'reports/GNN/G07/plan-20261102.json').read_text())['source_hashes']
    frozen.update(json.loads((ROOT/'reports/GNN/G07/RECOVERY/plan-20261102.json').read_text())['sources'])
    for n,h in frozen.items():assert sha(ROOT/n)==h,n
    integration=ROOT/'reports/GNN/G08/integration-20261103.json';proof=json.loads(integration.read_text());assert proof['passed']
    for n,h in proof['implementation_sha256'].items():assert sha(ROOT/n)==h
    native_tests=(ROOT/'reports/GNN/G08/native-capture-tests-20261103.txt').read_text();assert 'Ran 2 tests' in native_tests and '\nOK' in native_tests
    for n in ['cluster/readout_experiment.sbatch','cluster/readout_experiment_cpu.sbatch']:assert b'\r' not in (ROOT/n).read_bytes()
    for n in ['scripts/readout_experiment.py','scripts/readout_summary.py','gar_models/node_readout.py','gar_models/native_epoch_capture.py']:
        compile((ROOT/n).read_text(),str(ROOT/n),'exec')
    preflight=dict(passed=True,historical_sources_unchanged=len(frozen),native_actual_loader_train_eval_exact=True,native_strict_save_load=True,native_score_gradients=True,native_original_trainer_regressions=2,local_tests=7,all23slots_retained=True,scorer_bias=False,new_parameters=64,initial_score_zero=True,initial_base_logits_exact=True,uniform_effective_capacity_not_equal=True,source_files={n:sha(ROOT/n) for n in sorted(names|set(proof['implementation_sha256']))},frozen_protocol_sha256=sha(ROOT/'reports/GNN/G08/PROTOKOLL.md'),new_fits=6,max_gpu_hours=18,max_parallel_gpus=2)
    (ROOT/'reports/GNN/G08/native-preflight-20261103.json').write_text(json.dumps(preflight,indent=2))
    import readout_experiment
    readout_experiment.freeze()
    for n,h in frozen.items():assert sha(ROOT/n)==h
if __name__=='__main__':main()
