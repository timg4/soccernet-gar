from copy import deepcopy
import json
import unittest
import numpy as np
from gar_models.role_tables import enrich_frame


class RoleTableTests(unittest.TestCase):
    def row(self):
        return dict(frameNum=9, videoTimeMs=300, period=1, balls='[{"x":3,"y":4,"z":8,"visibility":"ESTIMATED"}]',
                    homePlayers=json.dumps([dict(jerseyNum=7,x=1,y=2,visibility='VISIBLE'), dict(jerseyNum=2,x=5,y=6,positionGroup='GK')]),awayPlayers='[]')

    def codes(self):
        a=np.zeros(23,dtype=np.int8);a[0]=5;a[1]=1;a[2]=2;return a

    def test_only_missing_role_changes_and_sort_order(self):
        row=self.row(); saved=deepcopy(row); result=enrich_frame(row,self.codes()); players=json.loads(result['homePlayers'])
        self.assertEqual(players[0]['positionGroup'],'DEF'); self.assertEqual(players[1]['positionGroup'],'GK')
        self.assertEqual(row,saved);self.assertEqual(result['balls'],row['balls'])
        for old,new in zip(json.loads(row['homePlayers']),players):
            self.assertEqual({k:v for k,v in old.items() if k!='positionGroup'},{k:v for k,v in new.items() if k!='positionGroup'})

    def test_empty_original_not_restored(self):
        row=self.row();row['balls']='null';row['homePlayers']='[]'
        self.assertEqual(enrich_frame(row,np.zeros(23,dtype=np.int8)),row)

    def test_conflict_blocks(self):
        a=self.codes();a[1]=3
        with self.assertRaises(ValueError):enrich_frame(self.row(),a)

    def test_no_role_for_missing_slot(self):
        a=self.codes();a[12]=2
        with self.assertRaises(ValueError):enrich_frame(self.row(),a)

    def test_no_fabricated_ball(self):
        row=self.row();row['balls']='null'
        with self.assertRaises(ValueError):enrich_frame(row,self.codes())

    def test_duplicate_identity_blocks(self):
        row=self.row();row['homePlayers']='[{"jerseyNum":2,"x":1,"y":1},{"jerseyNum":2,"x":2,"y":2}]'
        with self.assertRaises(ValueError):enrich_frame(row,self.codes())

    def test_remaining_missing_role_stays_missing(self):
        a=self.codes();a[2]=0;row=self.row();self.assertEqual(enrich_frame(row,a),row)


if __name__=='__main__':unittest.main()
