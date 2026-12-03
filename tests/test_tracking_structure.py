"""Slot identity must not be confused with input-list ordering or padding."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_tracking_structure import inspect_frames


def frame(jerseys, time, number):
    return {'homePlayers':json.dumps([{'jerseyNum':j,'x':j,'y':0} for j in jerseys]),
            'awayPlayers':'[]','videoTimeMs':time,'frameNum':number}


class StructureTests(unittest.TestCase):
    def test_unsorted_lists_preserve_identity_after_sorting(self):
        result=inspect_frames([frame([1,2,3],0,0),frame([3,1,2],360,9)])
        self.assertEqual(result['counts']['identity_changes'],0)
        self.assertEqual(result['counts']['slot_pairs'],3)
        self.assertEqual(result['observed_time_gaps_ms'],{'360':1})

    def test_dropped_player_really_changes_compressed_slot_identity(self):
        result=inspect_frames([frame([1,2,3],0,0),frame([2,3],360,9)])
        self.assertEqual(result['counts']['identity_changes'],2)
        self.assertEqual(result['identity_alignment']['indices'],[[0,1,2,3],[0,-1,1,2]])

    def test_empty_padding_does_not_create_observed_time_gap(self):
        result=inspect_frames([frame([],0,0),frame([1,2],0,0),frame([1,2],360,9)])
        self.assertEqual(result['counts']['slot_pairs'],2)
        self.assertEqual(result['counts']['nonpositive_observed_time_gaps'],0)


if __name__=='__main__':
    unittest.main()
