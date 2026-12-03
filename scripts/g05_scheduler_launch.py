"""Technical Slurm repair only: explicit vanilla CPU resources; frozen G05 stays intact."""
import argparse
import os
from pathlib import Path
import sys
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seed_stability as experiment

def launch_arguments(args):
    return ['cluster/seed_stability_cpu_r2.sbatch' if a=='cluster/seed_stability_cpu.sbatch' else a for a in args]

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['continue','summary']);parser.add_argument('plan',type=Path)
    a=parser.parse_args()
    original=experiment.submit
    experiment.submit=lambda args:original(launch_arguments(args))
    if a.command=='continue':experiment.advance(a.plan.resolve())
    else:experiment.summarize(a.plan.resolve())
