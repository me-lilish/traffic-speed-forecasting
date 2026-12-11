"""Preprocessing (fitted on training data only, inside an sklearn Pipeline) and
chronological splitting."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import TRAIN_FRAC, VAL_FRAC


def build_preprocessor(numeric: list, categorical: list, scale: bool) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), numeric)]
    if categorical:
        transformers.append((
            "cat",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                # Unseen categories at inference -> all-zero vector instead of crashing.
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical,
        ))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def chronological_split(df: pd.DataFrame, ts_col: str,
                        train_frac: float = TRAIN_FRAC, val_frac: float = VAL_FRAC):
    """Split on *timestamp boundaries* so identical timestamps never straddle two sets.

    Assumes df is already sorted by ts_col.
    """
    uniq = df[ts_col].drop_duplicates().sort_values().reset_index(drop=True)
    n = len(uniq)
    t_train_end = uniq.iloc[int(n * train_frac) - 1]
    t_val_end = uniq.iloc[int(n * (train_frac + val_frac)) - 1]
    train = df[df[ts_col] <= t_train_end]
    val = df[(df[ts_col] > t_train_end) & (df[ts_col] <= t_val_end)]
    test = df[df[ts_col] > t_val_end]
    assert train[ts_col].max() < val[ts_col].min() < val[ts_col].max() < test[ts_col].min()
    return train, val, test
