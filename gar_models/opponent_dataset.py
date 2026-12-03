"""G07 original observations; append fixed opponent links after native transforms."""
from .role_dataset import RoleTrackingDataset
from .opponent_edges import add_opponent_edges

class OpponentDataset(RoleTrackingDataset):
    def __init__(self,config,annotations_path,tables,mode,split):
        if mode not in ('control','opponents'):raise ValueError('Unknown topology mode')
        self.opponent_mode=mode
        super().__init__(config,annotations_path,tables,'original',split)

    def __getitem__(self,index):
        item=super().__getitem__(index)
        for graph in item['graphs']:
            graph.edge_index=add_opponent_edges(graph.x,graph.edge_index,self.opponent_mode)
        return item
