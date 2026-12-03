import copy
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
from duel_summary import predictions,criterion,TACKLE
from check_duel_execution import source_contract
from prepare_tracking_run import CLASSES

def example():
    metrics={v:dict(balanced_accuracy=ba,per_class=[dict(label=TACKLE,recall=r,f1=f)])
             for v,ba,r,f in [('original',.77,.55,.56),('duel',.78,.57,.57),('E01',.77,.55,.56),('G04',.78,.54,.58),('mixture',.79,.56,.59)]}
    return metrics,[dict(metrics=copy.deepcopy(metrics)) for _ in range(3)],dict(gain_pp_percentile_95_interval=[.1,2.])

class ExecutionTests(unittest.TestCase):
    def test_native_vs_alphabetic_tie_priority_and_invalid_vectors(self):
        columns=list(CLASSES);priority=['PASS']+[c for c in columns if c!='PASS']
        values=np.zeros((1,10));values[0,columns.index('PASS')]=.5;values[0,columns.index('HEADER')]=.5
        self.assertEqual(predictions(['train_000001'],values,columns,priority)['data'][0]['labels']['action']['label'],'PASS')
        self.assertEqual(predictions(['train_000001'],values,columns,sorted(columns))['data'][0]['labels']['action']['label'],'HEADER')
        bad=values.copy();bad[0,0]=np.nan
        with self.assertRaises(AssertionError):predictions(['train_000001'],bad,columns,priority)
        with self.assertRaises(AssertionError):predictions(['x','x'],np.repeat(values,2,axis=0),columns,priority)

    def test_ba_gain_cannot_hide_tackle_loss(self):
        metrics,folds,boot=example();self.assertTrue(criterion(metrics,folds,boot)['criterion_met'])
        metrics['duel']['per_class'][0]['recall']=.54
        self.assertFalse(criterion(metrics,folds,boot)['primary_criterion_met'])
        metrics,folds,boot=example();metrics['mixture']['per_class'][0]['f1']=.57
        self.assertFalse(criterion(metrics,folds,boot)['delivery_criterion_met'])

    def test_bootstrap_and_fold_guards(self):
        metrics,folds,boot=example();boot['gain_pp_percentile_95_interval']=None
        self.assertFalse(criterion(metrics,folds,boot)['criterion_met'])
        metrics,folds,boot=example()
        for f in folds[:2]:f['metrics']['duel']['balanced_accuracy']=.76
        self.assertFalse(criterion(metrics,folds,boot)['primary_criterion_met'])

    def test_correct_experiment_sources_and_native_capture(self):
        self.assertTrue(source_contract()['passed'])

if __name__=='__main__':unittest.main()
