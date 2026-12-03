"""Prepare explicit project-model runs after the full audit and CUDA check."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import yaml
from prepare_tracking_run import prepare,sha256,PROJECT_ROOT
from check_trajectory_prototype import validate_structure


def prepare_project(data_root,run_dir,seed,mode,monitor,phase,structure_path,prototype_path):
    if mode not in {'pointwise','temporal'} or phase not in {'smoke','full'}:
        raise ValueError('Invalid project model or phase')
    prototype=json.loads(prototype_path.read_text())
    if prototype.get('status')!='passed':raise ValueError('CUDA prototype check has not passed')
    for key,file in [('implementation_sha256','trajectory.py'),('data_adapter_sha256','data.py')]:
        if prototype[key]!=sha256(PROJECT_ROOT/'gar_models'/file):
            raise ValueError('Project implementation differs from the checked prototype')
    if prototype['structure_report_sha256']!=sha256(structure_path):
        raise ValueError('Prototype used a different structure audit')
    audit=prepare(data_root,run_dir,seed,'baseline',monitor)
    structure=json.loads(structure_path.read_text());validate_structure(structure,audit)
    path=run_dir/'config.yaml';config=yaml.safe_load(path.read_text())
    # The official model factory must reject this custom checkpoint rather than
    # accidentally loading it into the reference architecture.
    config['MODEL']['components']['tracking_encoder']['source']['name']=f'gar_trajectory_{mode}'
    if phase=='smoke':
        config['TRAIN']['epochs']=1
        config['TRAIN']['sampling']['samples_per_class']=32
    path.write_text(yaml.safe_dump(config,sort_keys=False))
    audit.update({'phase':f'architecture_{phase}','experiment':f'E12-{mode}',
                  'model_variant':mode,'config_sha256':sha256(path),
                  'structure_report':str(structure_path.resolve()),'structure_report_sha256':sha256(structure_path),
                  'prototype_check':str(prototype_path.resolve()),'prototype_check_sha256':sha256(prototype_path),
                  'implementation_sha256':prototype['implementation_sha256'],
                  'data_adapter_sha256':prototype['data_adapter_sha256'],
                  'factory':'gar_models.trajectory.TrackingWithTrajectory'})
    (run_dir/'manifest-audit.json').write_text(json.dumps(audit,indent=2))
    return audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--mode',choices=['pointwise','temporal'],required=True)
    p.add_argument('--monitor',choices=['loss','balanced_accuracy'],required=True)
    p.add_argument('--phase',choices=['smoke','full'],required=True)
    p.add_argument('--structure-report',type=Path,required=True);p.add_argument('--prototype-check',type=Path,required=True)
    a=p.parse_args();print(json.dumps(prepare_project(a.data_root,a.run_dir,a.seed,a.mode,a.monitor,a.phase,a.structure_report,a.prototype_check),indent=2))


if __name__=='__main__':main()
