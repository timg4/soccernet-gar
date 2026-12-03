from copy import deepcopy
from pathlib import Path
import sys
import unittest
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gar_models.ball_quality import append_ball_quality,BallQualityDataset,BallQualityTrackingModel


def features():
    x=torch.randn(16,23,8);x[:,0,2]=1;x[0,0]=-1
    return x


class ToyReference(nn.Module):
    def __init__(self):
        super().__init__();self.backbone=nn.Module();self.backbone.node_encoder=nn.Linear(8,64)
        self.head=nn.Linear(64,10)

    def forward(self,batch):return self.head(self.backbone.node_encoder(batch['x']))


class FakeGraph:
    def __init__(self,x,edges):self.x,self.edge_index=x,edges
    def clone(self):return deepcopy(self)


class BallQualityTests(unittest.TestCase):
    def test_all_original_values_and_missing_sentinels_stay_exact(self):
        x=features();before=x.clone()
        for mode in ['constant','real']:
            y=append_ball_quality(x,'M'+'E'*14+'V',mode)
            torch.testing.assert_close(y[...,:8],x,atol=0,rtol=0)
            self.assertEqual(int(y[:,1:,8:].count_nonzero()),0)
            self.assertEqual(tuple(y.shape),(16,23,12))
        torch.testing.assert_close(x,before,atol=0,rtol=0)

    def test_constant_channels_do_not_encode_visibility_changes(self):
        x=features();a='M'+'V'*15;b='M'+'E'*15
        torch.testing.assert_close(append_ball_quality(x,a,'constant'),append_ball_quality(x,b,'constant'),atol=0,rtol=0)
        self.assertFalse(torch.equal(append_ball_quality(x,a,'real'),append_ball_quality(x,b,'real')))

    def test_misaligned_missing_ball_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'missingness'):append_ball_quality(features(),'V'*16,'real')

    def test_dataset_preserves_graph_edges_labels_and_cached_inputs(self):
        x=features();edges=torch.tensor([[0,1],[1,0]])
        sample={'id':'clip','label':4,'seq_len':16,'graphs':[FakeGraph(v,edges) for v in x]}
        wrapped=BallQualityDataset([sample],{'clip':'M'+'V'*15},'real')[0]
        self.assertEqual(wrapped['label'],4)
        for old,new in zip(sample['graphs'],wrapped['graphs']):
            self.assertEqual(old.x.shape[-1],8)
            torch.testing.assert_close(old.edge_index,new.edge_index,atol=0,rtol=0)
            torch.testing.assert_close(old.x,new.x[:,:8],atol=0,rtol=0)

    def test_initial_function_shared_weights_parameter_count_and_rng(self):
        torch.manual_seed(42);base=ToyReference();original=deepcopy(base)
        state=torch.random.get_rng_state().clone();extended=BallQualityTrackingModel(base)
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        x=features();expected=original({'x':x})
        for mode in ['constant','real']:
            observed=extended({'x':append_ball_quality(x,'M'+'E'*15,mode)})
            torch.testing.assert_close(observed,expected,atol=1e-6,rtol=1e-6)
        self.assertEqual(sum(p.numel() for p in extended.parameters())-sum(p.numel() for p in original.parameters()),256)
        torch.testing.assert_close(original.head.weight,extended.reference.head.weight,atol=0,rtol=0)

    def test_real_extra_channels_receive_finite_gradients(self):
        model=BallQualityTrackingModel(ToyReference());x=features()
        model({'x':append_ball_quality(x,'M'+'E'*14+'V','real')}).square().mean().backward()
        gradient=model.reference.backbone.node_encoder.weight.grad[:,8:]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(),0)


if __name__=='__main__':unittest.main()
