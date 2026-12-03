"""Change only missing role fields before the unchanged original dataset pipeline."""
import hashlib
import io
from pathlib import Path
import pandas as pd
from opensportslib.datasets.classification_dataset import TrackingDataset
from .role_tables import enrich_frame
from .submission_io import TRACKING_COLUMNS


class RoleTrackingDataset(TrackingDataset):
    def __init__(self, config, annotations_path, tables, variant, split):
        if variant not in ('original', 'completed'):
            raise ValueError('Unknown role variant')
        self.role_tables = tables; self.role_variant = variant
        super().__init__(config, annotations_path, split=split)
        if self.preload_data:
            raise ValueError('Keep original on-the-fly parsing')
        self.path_ids = {}
        for sample in self.samples:
            if len(sample['video_paths']) != 1 or sample['id'] not in tables.codes:
                raise ValueError('Input does not belong to audited TRAIN')
            key = str(sample['video_paths'][0])
            if key in self.path_ids:
                raise ValueError('Ambiguous media identity')
            self.path_ids[key] = sample['id']

    def _load_tracking_clip(self, path):
        source = (Path(self.video_path) / path).resolve()
        if not source.is_relative_to(Path(self.video_path).resolve()):
            raise ValueError('Input leaves official TRAIN root')
        sid = self.path_ids[str(path)]; raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.role_tables.original_sha[sid]:
            raise ValueError('Original clip identity, clock or observations changed')
        df = pd.read_parquet(io.BytesIO(raw), columns=TRACKING_COLUMNS)
        if len(df) != 16:
            raise ValueError('Original sixteen timestamps required')
        if self.role_variant == 'completed':
            for i in range(16):
                row = df.iloc[i].to_dict(); enriched = enrich_frame(row, self.role_tables.codes[sid][i])
                for field in ['homePlayers', 'awayPlayers']:
                    df.at[df.index[i], field] = enriched[field]
        return df
