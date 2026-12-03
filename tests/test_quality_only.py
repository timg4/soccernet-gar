"""Check that the shortcut diagnostic receives only explicit quality features."""
from copy import deepcopy
from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_quality_only import feature_vector,split_indices,prediction_document


def quality_row():
    return {'ball_trace':'V'*8+'E'*4+'M'*4,'player_visible_trace':[11]*16,
            'player_visible':176,'player_estimated':176,'player_missing':0,'player_unknown':0,
            'player_confidence':{'LOW':176,'HIGH':176},'label':'PASS','game_id':'g','id':'sample'}


class QualityOnlyTests(unittest.TestCase):
    def test_labels_ids_coordinates_and_model_guesses_cannot_enter_features(self):
        first=quality_row();second=deepcopy(first)
        second.update(label='GOAL',game_id='other',id='other',x=100,y=-50,z=9,
                      predictions={'balanced_accuracy':'GOAL'})
        for view in ['ball_only','ball_and_player_quality']:
            a,names=feature_vector(first,view);b,_=feature_vector(second,view)
            np.testing.assert_array_equal(a,b)
            self.assertEqual(len(names),64 if view=='ball_only' else 89)

    def test_missing_estimated_and_unknown_are_distinct_onehots(self):
        row=quality_row();row['ball_trace']='VEMU'*4
        x,_=feature_vector(row,'ball_only')
        np.testing.assert_array_equal(x.reshape(16,4)[:4],np.eye(4))

    def test_ball_view_ignores_all_player_quality(self):
        a=quality_row();b=deepcopy(a);b['player_visible_trace']=[0]*16
        np.testing.assert_array_equal(feature_vector(a,'ball_only')[0],feature_vector(b,'ball_only')[0])
        self.assertFalse(np.array_equal(feature_vector(a,'ball_and_player_quality')[0],feature_vector(b,'ball_and_player_quality')[0]))

    def test_bad_source_flags_or_lengths_fail(self):
        for trace in ['V'*15,'V'*15+'X']:
            row=quality_row();row['ball_trace']=trace
            with self.assertRaises(ValueError):feature_vector(row,'ball_only')

    def test_fit_has_no_implicit_early_stopping(self):
        x=np.array([feature_vector(quality_row(),'ball_only')[0]]*40)
        y=np.array(['PASS','SHOT']*20)
        model=HistGradientBoostingClassifier(max_iter=2,early_stopping=False,class_weight='balanced',random_state=42)
        model.fit(x,y)
        self.assertEqual(model.n_iter_,2)
        self.assertEqual(model.predict_proba(x).shape,(40,2))

    def test_same_game_with_different_ids_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            fold={'splits':{}}
            for role in ['train','valid','assessment']:
                path=Path(directory)/f'{role}.json'
                path.write_text(json.dumps({'data':[{'id':role,'metadata':{'game_id':'same'},'labels':{'action':{'label':'PASS'}}}]}))
                fold['splits'][role]={'path':str(path)}
            with self.assertRaisesRegex(ValueError,'Shared games'):split_indices(fold,['train','valid','assessment'])

    def test_prediction_export_keeps_sample_alignment(self):
        result=prediction_document(['b','a'],['PASS','GOAL'],[.8,.6])
        self.assertEqual(result['data'][1]['id'],'a')
        self.assertEqual(result['data'][1]['labels']['action'],{'label':'GOAL','confidence':.6})
        with self.assertRaises(ValueError):prediction_document(['a'],['PASS','GOAL'])


if __name__=='__main__':unittest.main()
