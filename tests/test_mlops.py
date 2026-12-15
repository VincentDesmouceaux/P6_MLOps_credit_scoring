import mlflow
import optuna

from mlflow.tracking import MlflowClient


def test_mlflow_tracking(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    client = MlflowClient(tracking_uri=uri)

    experiment_id = client.create_experiment("credit-ci")
    run = client.create_run(experiment_id)
    run_id = run.info.run_id

    client.log_param(run_id, "model", "logistic")
    client.log_metric(run_id, "roc_auc", 0.85)
    client.set_terminated(run_id)

    saved = client.get_run(run_id)

    assert saved.data.params["model"] == "logistic"
    assert saved.data.metrics["roc_auc"] == 0.85
    assert saved.info.status == "FINISHED"


def test_optuna_optimization():
    def objective(trial):
        x = trial.suggest_float("x", -5, 5)
        return (x - 2) ** 2

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.RandomSampler(seed=42),
    )

    study.optimize(objective, n_trials=10)

    assert len(study.trials) == 10
    assert study.best_value >= 0
    assert study.best_value < 5
