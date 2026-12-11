"""Load a dataset CSV and validate its schema. Raw files are never modified."""
import pandas as pd

from .config import DatasetConfig


class SchemaError(ValueError):
    pass


def load_dataset(cfg: DatasetConfig) -> pd.DataFrame:
    if not cfg.csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {cfg.csv_path}. Download it from: {cfg.citation}"
        )
    df = pd.read_csv(cfg.csv_path)
    validate_schema(df, cfg)
    df = df.copy()
    df[cfg.timestamp_col] = pd.to_datetime(df[cfg.timestamp_col], errors="coerce")
    n_bad_ts = df[cfg.timestamp_col].isna().sum()
    if n_bad_ts:
        print(f"[load] dropping {n_bad_ts} rows with unparseable timestamps")
    df = df.dropna(subset=[cfg.timestamp_col, cfg.target])
    df = df.drop_duplicates()
    # Stable sort so equal timestamps keep file order -> reproducible splits.
    return df.sort_values(cfg.timestamp_col, kind="mergesort").reset_index(drop=True)


def validate_schema(df: pd.DataFrame, cfg: DatasetConfig) -> None:
    required = [cfg.target, cfg.timestamp_col, *cfg.numeric_features, *cfg.categorical_features]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(f"Missing columns in {cfg.csv_path.name}: {missing}")
    if not pd.api.types.is_numeric_dtype(df[cfg.target]):
        raise SchemaError(f"Target {cfg.target} is not numeric (dtype={df[cfg.target].dtype})")
    leaked = set(cfg.numeric_features + cfg.categorical_features) & set(cfg.excluded)
    if leaked:
        raise SchemaError(f"Excluded/leaky columns listed as features: {leaked}")
