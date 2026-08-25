# Fraud Detection MLOps Pipeline

An automated ML lifecycle loop: **train → evaluate → promote/reject → serve → monitor for drift.**

Retraining runs on a schedule, but a new model only replaces the current one
if it passes an explicit promotion check — no model reaches production
without clearing that bar. Every non-obvious design decision (dataset,
thresholds, scope trade-offs) is written out in [`DECISIONS.md`](DECISIONS.md).

## What it does

- **Data**: real credit card transactions (ULB Fraud Detection dataset),
  split by time — not randomly — into train / eval / current windows.
- **Train + evaluate**: trains a challenger model, evaluates it against a
  fixed eval set it never trains on.
- **Promote or reject**: a challenger is promoted only if it beats the
  current champion's F1 score without regressing recall (missing fraud is
  worse than a false alarm). Logged and versioned in MLflow.
- **Serve**: a FastAPI endpoint serves predictions from whichever model
  currently holds the `champion` alias.
- **Monitor for drift**: PSI-based drift detection compares the training
  window against a genuinely later time window, logged on a schedule.
- **Deploy**: containerized and deployed to Kubernetes (minikube), with
  Prometheus scraping metrics and alerting on error rate / latency / uptime.

## Stack

MLflow · FastAPI · Airflow · Kubernetes · Prometheus · Evidently (PSI drift)

## Run it locally

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest tests/ -v          # runs the full test suite
python -m src.champion_challenger.run_cycle   # one train/evaluate/promote cycle
uvicorn src.serving.app:app --reload          # serve predictions
```

```bash
curl localhost:8000/health
curl localhost:8000/model-info
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"features": [...29 numbers, same order as data/eval_set.csv columns...]}'
```

Inspect MLflow runs: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

## Airflow

```bash
python3.13 -m venv .venv-airflow && source .venv-airflow/bin/activate
pip install "apache-airflow==3.3.1" \
  --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-3.3.1/constraints-3.13.txt"

export AIRFLOW_HOME="$(pwd)/.airflow_home"
export AIRFLOW__CORE__DAGS_FOLDER="$(pwd)/airflow/dags"
airflow db migrate && airflow dags reserialize
airflow standalone   # UI at localhost:8080
```

## Kubernetes + Prometheus

```bash
eval $(minikube docker-env)
docker build -t mlops-serving:latest .
kubectl apply -f k8s/serving-deployment.yaml
```

Deploys the serving app with liveness/readiness probes, resource limits, a
ServiceMonitor for Prometheus scraping, and a PrometheusRule with alerts on
high error rate, high latency, and target down.
