import importlib

import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "numpy",
        "pandas",
        "sklearn",
        "mlflow",
        "lightgbm",
        "xgboost",
        "optuna",
        "matplotlib",
        "seaborn",
    ],
)
def test_dependency_import(module_name):
    module = importlib.import_module(module_name)
    assert module is not None
