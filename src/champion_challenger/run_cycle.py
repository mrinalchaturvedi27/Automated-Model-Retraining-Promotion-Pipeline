"""One champion-challenger cycle, wired through the MLflow Model Registry.

Run: python -m src.champion_challenger.run_cycle
"""
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from .data import load_eval_set, load_train_set
from .evaluate import evaluate
from .promote import should_promote
from .train import train_model

MODEL_NAME = "champion_challenger_model"
CHAMPION_ALIAS = "champion"

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("champion_challenger")


def _get_current_champion():
    client = MlflowClient()
    try:
        champion_version = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    except MlflowException:
        return None
    return client.get_run(champion_version.run_id).data.metrics


def run_cycle(**hyperparams) -> dict:
    X_train, y_train = load_train_set()
    X_eval, y_eval = load_eval_set()
    champion_metrics = _get_current_champion()

    with mlflow.start_run() as run:
        challenger_model = train_model(X_train, y_train, **hyperparams)
        challenger_metrics = evaluate(challenger_model, X_eval, y_eval)
        mlflow.log_params({"n_estimators": 100, "max_depth": "None", **hyperparams})
        mlflow.log_metrics(challenger_metrics)
        model_info = mlflow.sklearn.log_model(challenger_model, name="model")
        mv = mlflow.register_model(model_info.model_uri, MODEL_NAME)

        client = MlflowClient()

        if champion_metrics is None:
            client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, mv.version)
            reason = "PROMOTED: no existing champion, this is the initial model."
            mlflow.set_tag("promotion_decision", reason)
            return {"promoted": True, "reason": reason, "challenger_metrics": challenger_metrics}

        decision = should_promote(champion_metrics, challenger_metrics)
        mlflow.set_tag("promotion_decision", decision.reason)

        if decision.promote:
            client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, mv.version)

        return {
            "promoted": decision.promote,
            "reason": decision.reason,
            "champion_metrics": champion_metrics,
            "challenger_metrics": challenger_metrics,
        }


if __name__ == "__main__":
    result = run_cycle()
    for key, value in result.items():
        print(f"{key}: {value}")
