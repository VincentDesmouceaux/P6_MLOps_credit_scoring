import numpy as np
import pytest

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


@pytest.fixture
def dataset():
    X, y = make_classification(
        n_samples=300,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        random_state=42,
    )

    return train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )


@pytest.mark.parametrize(
    "model",
    [
        LogisticRegression(max_iter=1000),
        LGBMClassifier(
            n_estimators=20,
            verbosity=-1,
            n_jobs=1,
            random_state=42,
        ),
        XGBClassifier(
            n_estimators=20,
            max_depth=3,
            n_jobs=1,
            random_state=42,
            eval_metric="logloss",
        ),
    ],
    ids=["logistic-regression", "lightgbm", "xgboost"],
)
def test_model_training_and_prediction(model, dataset):
    X_train, X_test, y_train, y_test = dataset

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    assert len(probabilities) == len(y_test)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert roc_auc_score(y_test, probabilities) > 0.5


def test_model_serialization(dataset, tmp_path):
    import joblib

    X_train, X_test, y_train, _ = dataset

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    path = tmp_path / "model.joblib"
    joblib.dump(model, path)

    restored = joblib.load(path)

    np.testing.assert_allclose(
        model.predict_proba(X_test),
        restored.predict_proba(X_test),
    )
