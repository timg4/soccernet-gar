"""Geometry/clock logic only. Synthetic coordinates are not football labels."""
import copy
import json
import unittest
from gar_models.control_transition import clip_summary,frame_summary,any3,all3

def geometry():
    rows=[]
    for i in range(16):
        home=[dict(jerseyNum=str(j),x=20+j,y=0,visibility='VISIBLE') for j in range(11)]
        away=[dict(jerseyNum=str(j),x=-20-j,y=0,visibility='VISIBLE') for j in range(11)]
        home[0]['x']=.2 if i<8 else .9;away[0]['x']=.9 if i<8 else .2
        rows.append(dict(videoTimeMs=i*300,frameNum=i*9,period=1,balls=[dict(x=0.,y=0.,z=0.,visibility='VISIBLE')],homePlayers=home,awayPlayers=away))
    return rows

class ProxyTests(unittest.TestCase):
    def test_fixed_anchor_change_pressure_and_four_frame_stability(self):
        s=clip_summary(geometry())
        self.assertTrue(all(v is True for v in s['anchor_signals'].values()))
        self.assertEqual(s['frames'][7]['nearest_team'],'home');self.assertEqual(s['frames'][8]['nearest_team'],'away')
        self.assertAlmostEqual(s['frames'][7]['opponent_distance_m'],.7)

    def test_change_without_nearby_opponent_is_not_pressure_change(self):
        raw=geometry()
        for i,r in enumerate(raw):
            r['homePlayers'][0]['x']=0.;r['awayPlayers'][0]['x']=6.;r['balls'][0]['x']=.2 if i<8 else 5.8
        s=clip_summary(raw)['anchor_signals'];self.assertTrue(s['nearest_team_switch']);self.assertFalse(s['near_pressure_switch']);self.assertFalse(s['stable_near_pressure_switch'])

    def test_flicker_does_not_prove_persistent_change(self):
        raw=geometry();raw[9]=copy.deepcopy(raw[7]);raw[9]['videoTimeMs']=2700;raw[9]['frameNum']=81
        s=clip_summary(raw)['anchor_signals'];self.assertTrue(s['near_pressure_switch']);self.assertFalse(s['stable_near_pressure_switch'])

    def test_height_and_source_flags_do_not_silently_become_possession_labels(self):
        raw=geometry();expected=clip_summary(raw)['anchor_signals']
        for r in raw:r['balls'][0].update(z=5.,visibility='ESTIMATED')
        actual=clip_summary(raw);self.assertEqual(actual['anchor_signals'],expected)
        self.assertEqual(actual['frames'][8]['ball_z'],5.);self.assertEqual(actual['frames'][8]['ball_flag'],'ESTIMATED')

    def test_missing_and_exact_ties_remain_unknown(self):
        raw=geometry()
        for r in raw:r['homePlayers'][0]['x']=None
        self.assertTrue(all(v is None for v in clip_summary(raw)['anchor_signals'].values()))
        r=geometry()[0];r['awayPlayers'][0]['x']=-.2;self.assertIsNone(frame_summary(r)['nearest_team'])
        r=geometry()[0];r['homePlayers'][1]['x']=.2;s=frame_summary(r)
        self.assertEqual(s['nearest_team'],'home');self.assertIsNone(s['opponent_distance_m'])

    def test_reordering_json_and_clock_period_guard(self):
        raw=geometry();expected=clip_summary(raw)
        for r in raw:
            for k in ['homePlayers','awayPlayers']:r[k]=json.dumps(r[k][::-1])
        self.assertEqual(clip_summary(raw),expected)
        raw=geometry();raw[8]['period']=2;self.assertIsNone(clip_summary(raw)['transitions'][7]['nearest_team_switch'])
        raw=geometry();raw[8]['videoTimeMs']=raw[7]['videoTimeMs']
        with self.assertRaises(ValueError):clip_summary(raw)

    def test_three_valued_aggregation(self):
        self.assertIsNone(any3([False,None]));self.assertTrue(any3([True,None]));self.assertFalse(all3([False,None]));self.assertIsNone(all3([True,None]))

if __name__=='__main__':unittest.main()
