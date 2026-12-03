"""Delegate reference sampling and retain the already audited identity routing."""
from .data import AlignedTrackingDataset, trajectory_collate


class RelationDataset(AlignedTrackingDataset):
    @property
    def label_map(self):
        return self.dataset.label_map

    def num_classes(self):
        return self.dataset.num_classes()

    def get_sample_weights(self):
        return self.dataset.get_sample_weights()

    def get_class_weights(self, *args, **kwargs):
        return self.dataset.get_class_weights(*args, **kwargs)


relation_collate = trajectory_collate
