from copy import deepcopy
import json
import unittest

from gar_models.role_overlay import fill_frame,records


def player(number,role=None,x=1):
    return dict(jerseyNum=str(number),x=x,y=2,visibility='ESTIMATED',confidence='LOW',positionGroup=role)


def frame(players):
    return dict(frameNum=100,videoTimeMs=3333.5,period=1,homePlayers=json.dumps(players),awayPlayers='[]',
                balls=json.dumps([dict(x=3,y=4,z=9.07,visibility='ESTIMATED')]))


class RoleOverlayTest(unittest.TestCase):
    def test_only_missing_role_changes_and_high_ball_is_preserved(self):
        old=frame([player(3)]);source=frame([player(3,'DEF')]);source['tracking_valid']=True
        snapshot=deepcopy(old);out,c,issues=fill_frame(old,source,100)
        self.assertFalse(issues);self.assertEqual(c['filled_player_roles'],1)
        self.assertEqual(records(out['homePlayers'])[0]['positionGroup'],'DEF')
        self.assertEqual(out['balls'],old['balls']);self.assertEqual(old,snapshot)
        self.assertEqual(records(out['homePlayers'])[0]['visibility'],'ESTIMATED')

    def test_known_role_conflict_is_reported_and_not_overwritten(self):
        old=frame([player(3,'DEF')]);source=frame([player(3,'MID')]);source['tracking_valid']=True
        out,c,issues=fill_frame(old,source,100)
        self.assertEqual(out,old);self.assertEqual(c['known_role_conflicts'],1)
        self.assertIn('known_role_conflict',issues)

    def test_match_by_jersey_not_source_array_position(self):
        old=frame([player(22,x=4),player(3,x=1)]);source=frame([player(3,'DEF',x=1),player(22,'MID',x=4)]);source['tracking_valid']=True
        out,c,issues=fill_frame(old,source,100)
        self.assertFalse(issues);self.assertEqual(c['filled_player_roles'],2)
        self.assertEqual([(p['jerseyNum'],p['positionGroup']) for p in records(out['homePlayers'])],[('22','MID'),('3','DEF')])

    def test_unavailable_source_does_not_invent_roles(self):
        old=frame([player(3)]);source=frame([player(3,'DEF')]);source['tracking_valid']=False
        out,c,issues=fill_frame(old,source,100)
        self.assertEqual(out,old);self.assertEqual(c['unavailable_source_frames'],1);self.assertFalse(issues)

    def test_duplicate_source_identity_blocks_ambiguous_fill(self):
        old=frame([player(3)]);source=frame([player(3,'DEF'),player(3,'MID')]);source['tracking_valid']=True
        out,c,issues=fill_frame(old,source,100)
        self.assertEqual(out,old);self.assertEqual(c['ambiguous_source_player_keys'],1)
        self.assertIn('ambiguous_source_player_identity',issues)

    def test_empty_original_frame_is_not_recovered_from_dense_data(self):
        old=frame([]);old.update(frameNum=None,videoTimeMs=None,period=None,balls='[]')
        source=frame([player(3,'DEF')]);source['tracking_valid']=True
        out,c,issues=fill_frame(old,source,100)
        self.assertEqual(out,old);self.assertEqual(c['original_empty_player_frames_preserved'],1);self.assertFalse(issues)

    def test_clock_shift_is_blocking(self):
        old=frame([player(3)]);source=frame([player(3,'DEF')]);source.update(tracking_valid=True,videoTimeMs=3334)
        out,c,issues=fill_frame(old,source,100)
        self.assertEqual(out,old);self.assertIn('native_clock_or_period_mismatch',issues)

    def test_native_list_input_is_not_mutated(self):
        old=frame([player(3)]);old['homePlayers']=records(old['homePlayers']);snapshot=deepcopy(old)
        source=frame([player(3,'DEF')]);source['tracking_valid']=True
        out,c,issues=fill_frame(old,source,100)
        self.assertEqual(old,snapshot);self.assertFalse(issues)
        self.assertEqual(out['homePlayers'][0]['positionGroup'],'DEF')


if __name__=='__main__':unittest.main()
