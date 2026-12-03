"""G03: change only the GIN neighbor reduction; preserve the self term."""


def configure_aggregation(model, reduction):
    from torch_geometric.nn import GINConv
    from torch_geometric.nn.aggr import MeanAggregation, SumAggregation
    if reduction not in ('sum', 'mean'):
        raise ValueError('Expected sum or mean neighbor aggregation')
    layers = model.backbone.gcn_layers
    if len(layers) != 20 or any(type(layer.conv) is not GINConv for layer in layers):
        raise ValueError('Expected the pinned 20-layer GIN backbone')
    # Both names matter: propagate uses aggr_module; sparse fused dispatch uses aggr.
    # These reducers have no parameters/buffers and consume no random draws.
    for layer in layers:
        conv = layer.conv
        if conv.aggr not in ('add', 'sum', 'mean'):
            raise ValueError('Unexpected pre-existing neighbor reduction')
        if reduction == 'mean':
            conv.aggr = 'mean'
            conv.aggr_module = MeanAggregation()
        else:
            conv.aggr = 'add'
            conv.aggr_module = SumAggregation()
    model.gar_aggregation = reduction
    return model


def build_model(config, device, reduction):
    from opensportslib.models.base.tracking import TrackingModel
    return configure_aggregation(TrackingModel(config, device), reduction)
