"""Schedule-triggered champion-challenger retrain DAG.

Deliberately NOT drift-triggered — see mlops-platform-project-spec.md's
"Explicitly Out of Scope". Drift detection runs and logs on its own task
below, in parallel with the retrain path — it can flag drift (task goes
yellow/failed with the drifted columns in the log) but it never blocks or
triggers the retrain-and-promote path. Wiring it to trigger this DAG is a
noted extension, not implemented.

Each task shells out to the project's own ML virtualenv (.venv), not
Airflow's — Airflow's dependency pins and the project's ML libraries
(mlflow, evidently, scikit-learn) are kept in separate environments on
purpose. See DECISIONS.md, Phase 2, "Airflow: separate venv, tasks shell
out to the ML environment."
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pendulum
from airflow.sdk import dag, task

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_VENV_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python"


def _run_ml_module(module: str) -> None:
    result = subprocess.run(
        [str(ML_VENV_PYTHON), "-m", module],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"{module} failed with exit code {result.returncode}")


@dag(
    dag_id="champion_challenger_retrain",
    schedule="@weekly",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    tags=["mlops", "champion-challenger"],
)
def champion_challenger_retrain():
    @task
    def pull_data() -> None:
        """Ensure the fixed, versioned train/eval split exists on disk.

        There's no external data source in this project, so "pulling new
        data" here means regenerating the versioned split deterministically
        (fixed random seed) — a stand-in for a real ingestion step.
        """
        _run_ml_module("src.champion_challenger.data")

    @task
    def retrain_evaluate_promote() -> None:
        """Train a challenger, evaluate it against the current champion on
        the fixed eval set, and promote or discard.

        Kept as a single task rather than split into train / evaluate /
        promote tasks: splitting would mean passing a trained sklearn model
        between Airflow tasks via XCom, which isn't how you'd do this
        beyond a toy — a real setup would pass a run_id or artifact URI
        instead of the model object itself.
        """
        _run_ml_module("src.champion_challenger.run_cycle")

    @task
    def check_drift() -> None:
        """Log PSI drift per feature. `src.drift.monitor` exits 1 when
        drift is found, which surfaces this task as failed in the Airflow
        UI — a visible, actionable signal for a human, without raising
        into or blocking retrain_evaluate_promote, which runs independently
        on the same schedule.
        """
        _run_ml_module("src.drift.monitor")

    data = pull_data()
    data >> retrain_evaluate_promote()
    data >> check_drift()


champion_challenger_retrain()
