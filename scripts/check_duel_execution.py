"""Read-only launch contract checks; no scheduler mutation or model fitting."""
import ast
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))

def source_contract():
    import duel_experiment as execution
    assert execution.REPORT==ROOT/'reports/GNN/G09'
    assert execution.RUNROOT==Path('/data/fs201484/tg12829/sngar-runs/g09-duel-20261110-r1')
    assert execution.SEEDS==(42,) and execution.REDUCTIONS==('original','duel')
    source=(ROOT/'scripts/duel_experiment.py').read_text();tree=ast.parse(source)
    assert 'g08-readout' not in source and 'gar_models.node_readout' not in source
    functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    assert {'prepare','validate','freeze','advance','run_one','probabilities'}<=functions.keys()
    run=ast.unparse(functions['run_one']);assert 'capture.select_native(old)' in run
    assert "write(run / 'inner-replay.json', replay)" in run
    assert 'capture.observations' in run and 'capture.state_dict is not None' not in run
    for name in ['duel_experiment.sbatch','duel_experiment_cpu.sbatch']:
        data=(ROOT/'cluster'/name).read_bytes();assert b'\r' not in data and data.startswith(b'#!/usr/bin/env bash\n')
        assert b'scripts/duel_experiment.py' in data
    return dict(passed=True,experiment='G09',modes=['original','duel'],seeds=[42],full_fits=6,max_parallel_gpus=2,max_gpu_hours=18,native_epoch_capture=True)

if __name__=='__main__':
    import json
    print(json.dumps(source_contract(),indent=2))
