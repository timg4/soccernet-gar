import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'runs/graph-diagnosis-20261030/dependencies'))
import torch
from torch import nn
from torch_geometric.nn import GINConv
from gar_models.geometry_gate import GeometryTracking,edge_features

class Base(nn.Module):
    def __init__(self):
        super().__init__();self.backbone=nn.Module();self.backbone.gcn_layers=nn.ModuleList()
        for _ in range(20):
            layer=nn.Module();layer.conv=GINConv(nn.Identity(),train_eps=True);self.backbone.gcn_layers.append(layer)
    def forward(self,batch):
        x=batch['x']
        for l in self.backbone.gcn_layers:x=l.conv(x,batch['edge_index'])
        return x

def batch():
    x=torch.zeros(4,8,dtype=torch.float64);x[:,0]=torch.tensor([0.,.2,.7,-.1]);x[:,1]=torch.tensor([0.,.4,-.3,.1])
    return dict(x=x,edge_index=torch.tensor([[0,1,2],[1,0,1]]))

class GeometryTests(unittest.TestCase):
    def test_meters_orientation_zero_and_empty(self):
        b=batch();e=edge_features(b['x'],b['edge_index'],'geometry')
        torch.testing.assert_close(e[0],torch.tensor([-.17,-.2,(17**2+20**2)**.5/100],dtype=torch.float64))
        self.assertEqual(edge_features(b['x'],b['edge_index'],'zero').abs().sum(),0)
        self.assertEqual(edge_features(b['x'],b['edge_index'][:,:0],'geometry').shape,(0,3))
    def test_initial_exact_equivalence_rng_and_checkpoint(self):
        base=Base().double();reference=copy.deepcopy(base);rng=torch.get_rng_state().clone()
        model=GeometryTracking(base,'geometry').double()
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        torch.testing.assert_close(model(batch()),reference(batch()),rtol=0,atol=0)
        self.assertEqual(sum(p.numel() for p in model.parameters())-sum(p.numel() for p in base.parameters()),81)
        other=GeometryTracking(Base(),'geometry').double();other.load_state_dict(model.state_dict(),strict=True)
        torch.testing.assert_close(other(batch()),model(batch()),rtol=0,atol=0)
    def test_gradients_and_permutation_with_learned_gate(self):
        model=GeometryTracking(Base(),'geometry').double();b=batch()
        model(b).square().sum().backward()
        self.assertGreater(model.gate[-1].weight.grad.abs().sum(),0)
        with torch.no_grad():model.gate[-1].weight.fill_(.3)
        perm=torch.tensor([2,0,3,1]);inverse=torch.argsort(perm)
        transformed=dict(x=b['x'][perm],edge_index=inverse[b['edge_index']])
        torch.testing.assert_close(model(transformed),model(b)[perm],rtol=1e-12,atol=1e-10)
    def test_self_term_and_isolated_nodes_unchanged(self):
        model=GeometryTracking(Base(),'zero').double();b=batch()
        with torch.no_grad():model.gate[-1].bias.fill_(.8)
        self.assertTrue(torch.equal(model(b)[3],b['x'][3]))
        b['edge_index']=b['edge_index'][:,:0]
        torch.testing.assert_close(model(b),b['x'],rtol=0,atol=0)

if __name__=='__main__':unittest.main()
