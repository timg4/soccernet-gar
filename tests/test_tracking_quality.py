"""Guard source-quality semantics and confounding-sensitive error comparisons."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_tracking_quality import inspect_quality, status
from analyze_tracking_quality import matched_difference, rate


class QualityTests(unittest.TestCase):
    def test_origin_is_valid_and_missing_is_not_estimated(self):
        self.assertEqual(status({'x':0,'y':0,'visibility':'ESTIMATED'}),'ESTIMATED')
        for obj in [None,{'x':None,'y':0,'visibility':'VISIBLE'},
                    {'x':float('nan'),'y':0,'visibility':'ESTIMATED'}]:
            self.assertEqual(status(obj),'MISSING')
        self.assertEqual(status({'x':1,'y':2,'visibility':'unexpected'}),'UNKNOWN')

    def test_counts_include_absent_slots_without_invented_positions(self):
        p={'x':0,'y':0,'jerseyNum':3,'visibility':'ESTIMATED','confidence':'LOW'}
        frame={'balls':[dict(p,z=-.1)],'homePlayers':[p],'awayPlayers':[]}
        frames=[deepcopy(frame) for _ in range(16)]
        frames[0]['balls']=[]
        frames[1]['balls'][0]['visibility']='VISIBLE'
        q=inspect_quality(frames)
        self.assertEqual(q['ball_trace'],'MV'+'E'*14)
        self.assertEqual((q['ball_missing'],q['ball_visible'],q['ball_estimated']),(1,1,14))
        self.assertEqual((q['player_estimated'],q['player_missing']),(16,336))
        self.assertEqual(q['player_confidence'],{'LOW':16,'MISSING_COORDINATE':336})
        self.assertEqual(q['all_available_estimated_frames'],15)
        self.assertEqual(q['negative_ball_height_frames'],15)

    def test_unknown_quality_is_not_counted_as_fully_estimated(self):
        p={'x':1,'y':2,'visibility':'OTHER','jerseyNum':1}
        q=inspect_quality([{'balls':[p],'homePlayers':[p]}]*16)
        self.assertEqual(q['ball_unknown'],16)
        self.assertEqual(q['player_unknown'],16)
        self.assertEqual(q['all_available_estimated_frames'],0)

    def test_nonstandard_clip_length_fails(self):
        with self.assertRaises(ValueError):inspect_quality([{}]*15)


def examples(label,high,n,errors,game='g'):
    return [dict(label=label,game_id=game,high=high,
                 predictions={'m':('SHOT' if label!='SHOT' else 'PASS') if i<errors else label})
            for i in range(n)]


class MatchedAssociationTests(unittest.TestCase):
    def test_class_mixture_can_create_a_spurious_overall_gap(self):
        rows=(examples('PASS',True,10,1)+examples('PASS',False,90,9)
              +examples('SHOT',True,90,45)+examples('SHOT',False,10,5))
        self.assertAlmostEqual(rate([r for r in rows if r['high']],'m')['error_rate']
                               -rate([r for r in rows if not r['high']],'m')['error_rate'],.32)
        result=matched_difference(rows,'m',lambda r:r['high'],lambda r:True,
                                  minimum_cell=1,minimum_games=1,repeats=200)
        self.assertEqual(result['adjusted_error_gap_pp'],0)
        self.assertEqual(result['bootstrap']['interval'],[0,0])

    def test_games_are_matched_before_averaging(self):
        rows=(examples('PASS',True,10,1,'a')+examples('PASS',False,90,9,'a')
              +examples('PASS',True,90,45,'b')+examples('PASS',False,10,5,'b'))
        result=matched_difference(rows,'m',lambda r:r['high'],lambda r:True,
                                  minimum_cell=1,minimum_games=2,repeats=200)
        self.assertEqual(result['adjusted_error_gap_pp'],0)
        self.assertEqual(result['eligible_classes'],['PASS'])

    def test_support_rule_excludes_rare_class_and_keeps_gap_direction(self):
        rows=[]
        for game in ['a','b']:
            rows+=examples('PASS',True,20,8,game)+examples('PASS',False,20,2,game)
        rows+=examples('GOAL',True,1,0)+examples('GOAL',False,1,1)
        result=matched_difference(rows,'m',lambda r:r['high'],lambda r:True,
                                  minimum_cell=20,minimum_games=2,repeats=200)
        self.assertEqual(result['eligible_classes'],['PASS'])
        self.assertAlmostEqual(result['adjusted_error_gap_pp'],30)
        self.assertIn('GOAL',result['excluded_classes'])
        reverse=matched_difference(rows,'m',lambda r:not r['high'],lambda r:True,
                                  minimum_cell=20,minimum_games=2,repeats=200)
        self.assertAlmostEqual(reverse['adjusted_error_gap_pp'],-30)


if __name__=='__main__':unittest.main()
