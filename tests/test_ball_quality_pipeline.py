"""Q03 scientific isolation and strict checkpoint provenance, without GPU fitting."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import yaml
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT))
from prepare_tracking_run import CLASSES,sha256
from prepare_grouped_validation import create_protocol
from prepare_ball_quality_run import prepare_q03,validate_q03,smoke_rows
from run_ball_quality import require_metadata,inference_loader_settings
from summarize_ball_quality import subset_metrics,summarize_full
from gar_models.ball_quality import BallQualityDataset


class BallQualityPipelineTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);self.root=Path(temp.name)
        self.source=self.root/'data/train/train.json';self.source.parent.mkdir(parents=True)
        rows=[{'id':f'{game}:{label}','metadata':{'game_id':str(game)},
               'inputs':[{'type':'tracking_parquet','path':f'{game}.parquet'}],
               'labels':{'action':{'label':label}}} for game in range(15) for label in sorted(CLASSES)]
        self.source.write_text(json.dumps({'hf_split':'train','data':rows}))
        self.protocol_path=self.root/'grouped/protocol.json'
        protocol=create_protocol(self.source,self.protocol_path.parent)
        quality=self.root/'quality.jsonl.gz';quality.write_bytes(b'not read by preparation')
        self.plan_path=self.root/'plan.json'
        recipe=yaml.safe_load((ROOT/'configs/upstream_tracking.yaml').read_text())['TRAIN']
        recipe['selection'].update(monitor='balanced_accuracy',mode='max')
        self.plan={'experiment':'Q03','variants':['constant','real'],'model_seed':42,
            'implementation_sha256':{'gar_models/ball_quality.py':sha256(ROOT/'gar_models/ball_quality.py')},
            'grouped_protocol_path':str(self.protocol_path),'grouped_protocol_sha256':sha256(self.protocol_path),
            'train_manifest_path':str(self.source),'train_manifest_sha256':protocol['source']['sha256'],
            'quality_file':str(quality),'quality_file_sha256':sha256(quality),'training_recipe':recipe}
        self.plan_path.write_text(json.dumps(self.plan))

    def prepare(self,variant='real'):
        path=self.root/variant
        audit=prepare_q03(self.plan_path,0,variant,'smoke',path)
        return path,audit

    def test_smoke_has_fixed_class_coverage_and_no_outer_training_alias(self):
        path,audit=self.prepare()
        config=yaml.safe_load((path/'config.yaml').read_text())
        self.assertEqual(set(audit['train']['class_counts']),CLASSES)
        self.assertLessEqual(audit['train']['count'],80)
        self.assertEqual(config['TRAIN']['epochs'],1)
        self.assertEqual(config['TRAIN']['sampling']['samples_per_class'],32)
        self.assertEqual(config['DATA']['inputs']['tracking']['params']['objects']['feature_dim'],8)
        self.assertEqual(config['DATA']['common']['splits']['test'],config['DATA']['common']['splits']['valid'])
        self.assertNotIn(audit['assessment']['path'],(path/'config.yaml').read_text())
        self.assertEqual(validate_q03(path)[0],audit)

    def test_variants_have_same_training_recipe(self):
        a,_=self.prepare('constant');b,_=self.prepare('real')
        ac=yaml.safe_load((a/'config.yaml').read_text());bc=yaml.safe_load((b/'config.yaml').read_text())
        self.assertEqual(ac['TRAIN'],bc['TRAIN']);self.assertEqual(ac['MODEL'],bc['MODEL'])
        self.assertEqual(ac['DATA']['inputs'],bc['DATA']['inputs'])

    def test_full_run_requires_both_functional_smokes(self):
        with self.assertRaisesRegex(ValueError,'both functional smokes'):
            prepare_q03(self.plan_path,0,'real','full',self.root/'full')

    def test_leaked_assessment_rejected_even_if_config_hash_is_updated(self):
        path,audit=self.prepare();config=yaml.safe_load((path/'config.yaml').read_text())
        config['DATA']['common']['splits']['test']['annotation_path']=audit['assessment']['path']
        (path/'config.yaml').write_text(yaml.safe_dump(config));audit['config_sha256']=sha256(path/'config.yaml')
        (path/'manifest-audit.json').write_text(json.dumps(audit))
        with self.assertRaisesRegex(ValueError,'alias'):validate_q03(path)

    def test_recipe_changes_rejected_even_if_config_hash_is_updated(self):
        path,audit=self.prepare();config=yaml.safe_load((path/'config.yaml').read_text())
        config['TRAIN']['optimizer']['lr']=.1
        (path/'config.yaml').write_text(yaml.safe_dump(config));audit['config_sha256']=sha256(path/'config.yaml')
        (path/'manifest-audit.json').write_text(json.dumps(audit))
        with self.assertRaisesRegex(ValueError,'recipe'):validate_q03(path)

    def test_smoke_selection_does_not_depend_on_input_order(self):
        doc=json.loads(self.source.read_text());a=smoke_rows(doc)
        doc['data'].reverse();self.assertEqual(a,smoke_rows(doc))

    def test_partial_full_results_cannot_be_scored(self):
        ledger=self.root/'ledger.txt';ledger.write_text(str(self.root/'not-finished')+'\n')
        with self.assertRaisesRegex(ValueError,'all six completed'):
            summarize_full(self.plan_path,ledger,self.root/'summary.json')


class CheckpointAndSubgroupTests(unittest.TestCase):
    def test_normalized_loader_schema_uses_reference_pin_memory_default(self):
        from types import SimpleNamespace
        options=SimpleNamespace(batch_size=32,num_workers=8)
        self.assertTrue(inference_loader_settings(options,torch.device('cuda'))['pin_memory'])
        self.assertFalse(inference_loader_settings(options,torch.device('cpu'))['pin_memory'])
        options.pin_memory=False
        self.assertFalse(inference_loader_settings(options,torch.device('cuda'))['pin_memory'])

    def test_structurally_identical_but_wrong_variant_or_class_order_is_rejected(self):
        expected={'variant':'real','classes':['PASS','SHOT']}
        state={'gar_model':deepcopy(expected),'state_dict':{'w':torch.ones(1)}}
        require_metadata(state,expected)
        for changed in [{'variant':'constant','classes':['PASS','SHOT']},{'variant':'real','classes':['SHOT','PASS']}]:
            state['gar_model']=changed
            with self.assertRaisesRegex(ValueError,'mismatch'):require_metadata(state,expected)

    def test_incomplete_class_subgroup_has_counts_but_no_ten_class_ba(self):
        truth={'data':[{'id':'a','labels':{'action':{'label':'PASS'}}}]}
        pred={'data':[{'id':'a','labels':{'action':{'label':'SHOT'}}}]}
        result=subset_metrics(truth,truth,pred)
        self.assertFalse(result['complete_ten_classes']);self.assertIsNone(result['metrics'])
        row=next(r for r in result['per_class'] if r['label']=='PASS')
        self.assertEqual((row['support'],row['constant_correct'],row['real_correct']),(1,1,0))

    def test_dataset_sampling_metadata_is_delegated_unchanged(self):
        class Reference:
            label_map={0:'PASS',1:'SHOT'}
            def num_classes(self):return 2
            def get_sample_weights(self):return torch.tensor([.2,.8])
            def get_class_weights(self,num_classes=None):return num_classes
        source=Reference();wrapped=BallQualityDataset(source,{},'constant')
        self.assertIs(wrapped.label_map,source.label_map);self.assertEqual(wrapped.num_classes(),2)
        torch.testing.assert_close(wrapped.get_sample_weights(),source.get_sample_weights())
        self.assertEqual(wrapped.get_class_weights(num_classes=2),2)


if __name__=='__main__':unittest.main()
