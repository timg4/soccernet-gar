"""Hardware-only startup check: one CUDA tensor reduction, no data or model."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    import torch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        raise ValueError('Never overwrite a startup proof')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise ValueError('Exactly one allocated CUDA GPU is required')
    # Slurm may report a resolved mask instead of the requested mode name.
    # Check the effective footprint; the exact srun flag is checked independently.
    affinity=sorted(os.sched_getaffinity(0))
    if not 1<=len(affinity)<=44:
        raise ValueError('Unexpected single-GPU CPU affinity footprint: '+str(len(affinity)))
    x=torch.ones(1024,device='cuda')
    value=x.sum().item()
    torch.cuda.synchronize()
    if value!=1024:
        raise ValueError('GPU hardware reduction failed')
    result=dict(passed=True,job_id=os.environ.get('SLURM_JOB_ID'),
                gpu=torch.cuda.get_device_name(0),cuda_devices=torch.cuda.device_count(),
                cpu_binding_type=os.environ.get('SLURM_CPU_BIND_TYPE'),
                requested_srun_binding='cores',
                cpu_binding_list=os.environ.get('SLURM_CPU_BIND_LIST'),
                cpu_affinity=affinity,torch=torch.__version__,
                cpus_per_task=os.environ.get('SLURM_CPUS_PER_TASK'),
                gpu_reduction_result=value,training=False,model_loaded=False,data_read=False,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
