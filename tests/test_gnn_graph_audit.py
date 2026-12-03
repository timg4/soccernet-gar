"""Graph diagnostics must distinguish direct edges from indirect communication."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

SPEC=importlib.util.spec_from_file_location('gnn_audit',Path(__file__).resolve().parents[1]/'scripts/audit_gnn_graphs.py')
audit=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(audit)


def nodes(ball=False):
    x=np.full((23,8),-200.,dtype=np.float32)
    x[1]=[1,1,0,1,0,0,0,-200]
    x[12]=[2,2,0,0,1,0,0,-200]
    if ball:x[0]=[0,0,1,0,0,0,0,1]
    return x


class GNNGraphAuditTest(unittest.TestCase):
    def test_ball_bridge_is_connected_without_direct_player_edges(self):
        e=np.array([[0,1,0,12],[1,0,12,0]])
        c=audit.graph_counts(nodes(True),['BALL']+['']*22,e)
        self.assertEqual(c['frames_without_player_player_edges'],1)
        self.assertEqual(c['isolated_valid_players'],0)
        self.assertEqual(c['component_count_1'],1)
        self.assertEqual(c['directed_opponent_pairs_reachable_within_two_hops'],2)

    def test_missing_ball_and_missing_roles_really_isolate_players(self):
        c=audit.graph_counts(nodes(),['']*23,np.zeros((2,0),dtype=np.int64))
        self.assertEqual(c['isolated_valid_players'],2)
        self.assertEqual(c['component_count_2'],1)
        self.assertEqual(c['directed_opponent_pairs_reachable_within_two_hops'],0)
        self.assertEqual(c['padded_slots'],21)

    def test_same_team_chain_remains_connected_without_ball(self):
        x=nodes();x[12]=-200.;x[2]=[2,1,0,1,0,0,0,-200];x[3]=[3,1,0,1,0,0,0,-200]
        p=['']*23;p[1:4]=['GK','DEF','MID']
        e=np.array([[1,2,2,3],[2,1,3,2]])
        c=audit.graph_counts(x,p,e)
        self.assertEqual(c['players_with_recognized_role'],3)
        self.assertEqual(c['isolated_valid_players'],0)
        self.assertEqual(c['component_count_1'],1)

    def test_missing_node_cannot_be_an_edge_endpoint(self):
        with self.assertRaisesRegex(ValueError,'missing/out-of-range'):
            audit.graph_counts(nodes(),['']*23,np.array([[1,3],[3,1]]))

    def test_nonfinite_features_cannot_be_silently_counted(self):
        x=nodes();x[1,0]=np.nan
        with self.assertRaisesRegex(ValueError,'Nonfinite'):
            audit.graph_counts(x,['']*23,np.zeros((2,0),dtype=np.int64))


if __name__=='__main__':unittest.main()
