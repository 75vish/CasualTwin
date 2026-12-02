import numpy as np
import pandas as pd
from .config import Config


def load_csv(path: str, cfg: Config) -> pd.DataFrame:
    return clean(pd.read_csv(path), cfg)


def clean(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    df = df.copy()
    if cfg.time_col and cfg.time_col in df.columns:
        df[cfg.time_col] = pd.to_datetime(df[cfg.time_col], errors="coerce")
        df = df.dropna(subset=[cfg.time_col]).sort_values(cfg.time_col).set_index(cfg.time_col)
        step = df.index.to_series().diff().median()
        if pd.notna(step) and step > pd.Timedelta(0):
            num = df.select_dtypes(include=[np.number])
            df = num.resample(step).mean()
    df = df.select_dtypes(include=[np.number]).interpolate(limit=5).dropna()
    keep = [c for c in df.columns if df[c].std() > 1e-12 or c == cfg.target]
    return df[keep].reset_index(drop=True)