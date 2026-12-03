"""Only feature-bearing tracking columns may enter label-blind inference."""
TRACKING_COLUMNS = ['videoTimeMs', 'frameNum', 'period', 'balls', 'homePlayers', 'awayPlayers']


def read_tracking_columns(path):
    import pandas as pd
    return pd.read_parquet(path, columns=TRACKING_COLUMNS)
