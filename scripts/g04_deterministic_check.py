"""Isolate exact CUDA equivalence checks from unchanged production training."""
from pathlib import Path
import os,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
import torch
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
from check_g04_final_integration import check
check('cuda')
target=ROOT/'reports/DELIVERY/G04/deterministic-check-context-20261103.json';assert not target.exists()
target.write_text(json.dumps(dict(exact_check_only=True,separate_process=True,deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],tf32=False,production_training_flags_changed=False),indent=2))
