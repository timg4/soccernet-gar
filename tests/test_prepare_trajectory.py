"""Custom runs must remain isolated, auditable and faithful to the recipe."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from prepare_tracking_run import CLASSES,read_manifest,sha256
from prepare_trajectory_run import prepare_project


class PrepareTrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.data=self.root/'data'
        manifests={}
        for split in ('train','valid'):
            path=self.data/split/f'{split}.json';path.parent.mkdir(parents=True)
            rows=[{'id':f'{split}_{i}','metadata':{'game_id':split},
                   'labels':{'action':{'label':label}}} for i,label in enumerate(sorted(CLASSES))]
            path.write_text(json.dumps({'data':rows}));_,manifests[split]=read_manifest(path)
        self.structure=self.root/'structure.json'
        self.structure.write_text(json.dumps({'complete':True,'processed_clips':20,'expected_clips':20,
            'errors':[],'manifests':manifests,'identity_alignments':{'train':{},'valid':{}},
            'splits':{s:{'frame_counts':{'16':10},'counts':{'identity_changes':0}} for s in manifests}}))
        self.prototype=self.root/'prototype.json'
        self.prototype_data={'status':'passed','implementation_sha256':sha256(ROOT/'gar_models/trajectory.py'),
            'data_adapter_sha256':sha256(ROOT/'gar_models/data.py'),
            'structure_report_sha256':sha256(self.structure)}
        self.prototype.write_text(json.dumps(self.prototype_data))

    def prepare(self,mode,phase):
        output=self.root/f'{mode}-{phase}'
        report=prepare_project(self.data,output,42,mode,'balanced_accuracy',phase,self.structure,self.prototype)
        return yaml.safe_load((output/'config.yaml').read_text()),report

    def test_full_runs_preserve_training_recipe_and_require_explicit_factory(self):
        expected=yaml.safe_load((ROOT/'configs/upstream_tracking.yaml').read_text())
        expected['TRAIN']['selection'].update(monitor='balanced_accuracy',mode='max')
        for mode in ('pointwise','temporal'):
            config,report=self.prepare(mode,'full')
            self.assertEqual(config['TRAIN'],expected['TRAIN'])
            self.assertEqual(config['DATA']['inputs'],expected['DATA']['inputs'])
            self.assertEqual(config['MODEL']['components']['tracking_encoder']['params'],
                             expected['MODEL']['components']['tracking_encoder']['params'])
            self.assertEqual(config['MODEL']['components']['tracking_encoder']['source']['name'],f'gar_trajectory_{mode}')
            self.assertEqual(report['factory'],'gar_models.trajectory.TrackingWithTrajectory')
            self.assertEqual(config['DATA']['common']['splits']['test'],config['DATA']['common']['splits']['valid'])

    def test_smoke_has_explicit_small_budget(self):
        config,report=self.prepare('temporal','smoke')
        self.assertEqual(config['TRAIN']['epochs'],1)
        self.assertEqual(config['TRAIN']['sampling']['samples_per_class'],32)
        self.assertEqual(report['phase'],'architecture_smoke')

    def test_changed_implementation_cannot_reuse_prototype_approval(self):
        self.prototype_data['data_adapter_sha256']='0'*64
        self.prototype.write_text(json.dumps(self.prototype_data))
        with self.assertRaisesRegex(ValueError,'differs from the checked prototype'):
            self.prepare('temporal','full')


if __name__=='__main__':unittest.main()
