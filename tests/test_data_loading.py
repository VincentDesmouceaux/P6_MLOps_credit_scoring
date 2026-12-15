import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def credit_data():
    return pd.DataFrame(
        {
            "SK_ID_CURR": [100001, 100002, 100003, 100004],
            "AMT_INCOME_TOTAL": [45000, 62000, 38000, 81000],
            "AMT_CREDIT": [12000, 18000, 25000, 15000],
            "TARGET": [0, 0, 1, 0],
        }
    )


def test_csv_roundtrip(credit_data, tmp_path):
    path = tmp_path / "credit.csv"
    credit_data.to_csv(path, index=False)
    loaded = pd.read_csv(path)
    pd.testing.assert_frame_equal(credit_data, loaded)


def test_unique_customer_ids(credit_data):
    assert credit_data["SK_ID_CURR"].is_unique


def test_binary_target(credit_data):
    assert set(credit_data["TARGET"].unique()) == {0, 1}


def test_missing_values(credit_data):
    assert not credit_data.isna().any().any()


def test_credit_income_ratio(credit_data):
    ratio = (
        credit_data["AMT_CREDIT"]
        / credit_data["AMT_INCOME_TOTAL"]
    )
    assert np.isfinite(ratio).all()
    assert (ratio > 0).all()


def test_parquet_roundtrip(credit_data, tmp_path):
    path = tmp_path / "credit.parquet"
    credit_data.to_parquet(path, index=False)
    loaded = pd.read_parquet(path)
    pd.testing.assert_frame_equal(credit_data, loaded)
