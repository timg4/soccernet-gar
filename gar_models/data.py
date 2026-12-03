"""Apply sparse audited identity routing to the extra trajectory branch only."""
from __future__ import annotations

import torch
from torch.utils.data import Dataset

from .trajectory import align_trajectory_features


class AlignedTrackingDataset(Dataset):
    def __init__(self,dataset,alignments: dict):
        self.dataset,self.alignments=dataset,alignments

    def __len__(self):return len(self.dataset)

    def __getitem__(self,index):
        item=dict(self.dataset[index])
        mapping=self.alignments.get(item['id'])
        if mapping is not None:item['_trajectory_indices']=torch.tensor(mapping['indices'],dtype=torch.long)
        return item


def trajectory_collate(batch):
    from opensportslib.core.utils.data import tracking_collate_fn
    result=tracking_collate_fn(batch)
    if not any('_trajectory_indices' in item for item in batch):return result
    aligned=[]
    for item in batch:
        features=torch.stack([graph.x for graph in item['graphs']])
        mapping=item.get('_trajectory_indices')
        aligned.append(align_trajectory_features(features,mapping) if mapping is not None else features)
    frames=aligned[0].shape[0];nodes=max(x.shape[1] for x in aligned)
    padded=aligned[0].new_zeros((len(batch),frames,nodes,8))
    for i,features in enumerate(aligned):padded[i,:,:features.shape[1]]=features
    result['trajectory_x']=padded
    return result
