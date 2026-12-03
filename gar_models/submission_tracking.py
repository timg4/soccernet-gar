"""Restrict I/O; preserve every pinned reference parsing/graph operation."""
from pathlib import Path
from opensportslib.datasets.classification_dataset import TrackingDataset
from .submission_io import read_tracking_columns


class LabelBlindTrackingDataset(TrackingDataset):
    def _load_tracking_clip(self, path):
        root = Path(self.video_path).resolve()
        full = (root / path).resolve()
        if not full.is_relative_to(root):
            raise ValueError('Tracking media leaves selected inference root')
        return read_tracking_columns(full)
