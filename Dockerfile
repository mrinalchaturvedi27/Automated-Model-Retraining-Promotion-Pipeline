# Serving image for the FastAPI champion-challenger endpoint.
#
# The MLflow registry (mlflow.db) and its model artifacts (mlruns/) are
# baked into the image at build time rather than the pod talking to a live
# MLflow server over the network. This keeps the Kubernetes wrapper to a
# single deployable — no in-cluster MLflow service, no shared volume, no
# extra moving part. The direct consequence, matching the spec's own
# "rollback is a manual redeploy" scope note: picking up a newly promoted
# champion means rebuilding and redeploying this image, not a live
# in-cluster refresh. See DECISIONS.md, Phase 3.
FROM python:3.13-slim

# mlflow.db (sqlite) stores each run/model's artifact location as an
# ABSOLUTE host path, not a relative one — that's how the local file store
# writes it. Rather than rewrite those paths in the DB (which would break
# it for local `uvicorn --reload` use against the same file), WORKDIR
# mirrors the host project path exactly, so the baked-in absolute paths
# resolve unchanged inside the container too. See DECISIONS.md, Phase 3.
#
# PROJECT_ROOT is a build ARG rather than a literal path so the image
# builds on any machine — pass --build-arg PROJECT_ROOT=$(pwd) at build
# time. The default below only holds for this repo's original clone
# location; a real fix is to stop using the sqlite local file store's
# absolute artifact paths (e.g. point MLflow at a relative/env-configured
# artifact root) so this ARG isn't needed at all — noted as a follow-up,
# not done here to avoid re-registering every existing run.
ARG PROJECT_ROOT=/Users/mrinalchaturvedi/Developer/MLOPs
WORKDIR ${PROJECT_ROOT}

COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

COPY src/ src/
COPY data/ data/
COPY mlflow.db .
COPY mlruns/ mlruns/

EXPOSE 8000

CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
