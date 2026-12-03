import numpy as np
import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS, RAW_COLUMNS, V_COLUMNS
from src.data_preprocessing import (apply_preprocessor, clean_data, engineer_features,
                                    make_preprocessor)


def make_raw(n=5):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=V_COLUMNS)
    df.insert(0, "Time", np.arange(n) * 4000.0)
    df["Amount"] = rng.uniform(0, 500, n)
    return df[RAW_COLUMNS]


def test_clean_data_removes_duplicates_and_nulls():
    df = make_raw(4)
    dirty = pd.concat([df, df.iloc[[0]]])
    dirty.iloc[1, 1] = np.nan
    assert len(clean_data(dirty)) == 3


def test_engineer_features_columns_and_values():
    feats = engineer_features(make_raw())
    assert list(feats.columns) == FEATURE_COLUMNS
    assert feats["Hour"].between(0, 23).all()
    assert feats.loc[0, "Amount_log"] == pytest.approx(np.log1p(make_raw().loc[0, "Amount"]))


def test_engineer_features_missing_column():
    with pytest.raises(ValueError):
        engineer_features(make_raw().drop(columns=["Amount"]))


def test_preprocessor_keeps_column_order():
    feats = engineer_features(make_raw(20))
    pre = make_preprocessor().fit(feats)
    out = apply_preprocessor(pre, feats)
    assert list(out.columns) == FEATURE_COLUMNS
    assert out["Amount_log"].mean() == pytest.approx(0, abs=1e-9)
