import unittest
import torch
from gar_models.opponent_edges import add_opponent_edges

def data():
    x=torch.zeros(5,8);x[:,0]=torch.tensor([0.,0.,3.,8.,40.])/85
    x[0,2]=1;x[1,3]=1;x[2:,4]=1
    return x,torch.tensor([[0,1],[1,0]])
def pairs(edges):return set(map(tuple,edges.T.tolist()))

class OpponentTests(unittest.TestCase):
    def test_directed_nearest_radius_and_original_order(self):
        x,e=data();out=add_opponent_edges(x,e,'opponents')
        self.assertTrue(torch.equal(out[:,:e.shape[1]],e));self.assertEqual(pairs(out)-pairs(e),{(2,1),(1,2)})
        self.assertIs(add_opponent_edges(x,e,'control'),e)
    def test_incoming_cap_and_ball_exclusion(self):
        x,e=data();x[3,0]=4/85;out=add_opponent_edges(x,e,'opponents')[:,e.shape[1]:]
        self.assertTrue(all(int((out[1]==i).sum())<=1 for i in range(5)));self.assertNotIn(0,out.flatten().tolist())
    def test_ties_skip_target_without_index_priority(self):
        x,e=data();x[3,0]=-3/85;out=add_opponent_edges(x,e,'opponents')[:,e.shape[1]:]
        self.assertNotIn(1,out[1].tolist())
    def test_missing_and_empty(self):
        x,e=data();x[2,:2]=-2
        self.assertTrue(torch.equal(add_opponent_edges(x,e,'opponents'),e))
        self.assertEqual(add_opponent_edges(x[:0],e[:,:0],'opponents').shape,(2,0))
    def test_permutation_flips_and_team_swap(self):
        x,e=data();base=pairs(add_opponent_edges(x,e,'opponents'))
        for axis in [0,1]:
            a=x.clone();a[:,axis]*=-1;self.assertEqual(pairs(add_opponent_edges(a,e,'opponents')),base)
        a=x.clone();a[:,[3,4]]=a[:,[4,3]];self.assertEqual(pairs(add_opponent_edges(a,e,'opponents')),base)
        perm=torch.tensor([3,0,4,1,2]);inverse=perm.argsort()
        self.assertEqual(pairs(perm[add_opponent_edges(x[perm],inverse[e],'opponents')]),base)
    def test_boundary_and_idempotence(self):
        x,e=data();x[2,0]=5/85;out=add_opponent_edges(x,e,'opponents')
        self.assertIn((2,1),pairs(out));self.assertTrue(torch.equal(add_opponent_edges(x,out,'opponents'),out))

if __name__=='__main__':unittest.main()
