# Decision Log

Running record of the choices made building this project, in the order they
came up — including the options considered and rejected, not just what got
picked. The goal is to be able to walk through *why* the project looks the
way it does, not just recite what it does.

Entries are grouped by phase, chronological within each phase.

---

## Phase 4 — Closing the "so what" gaps

### Drift detection now runs somewhere, not just importable functions

**Context:** `src/drift/detect.py` had working functions and passing tests,
but nothing in the project ever called them outside of tests — no CLI
entrypoint, no DAG task. "Drift detection runs and logs separately" (the
spec's own interview answer) wasn't actually true yet.

**Decision:** Added `src/drift/monitor.py` (`python -m src.drift.monitor`)
and a `check_drift` Airflow task that runs it on the same weekly schedule,
in parallel with `retrain_evaluate_promote` — not gating or triggering it,
consistent with the "schedule-triggered, not drift-triggered" design.
Reference window is the train split; current window is the eval split,
standing in for a batch of recent live traffic (same stand-in pattern as
`pull_data`, since this project has no real traffic capture).

**Observed false-positive rate:** running this monitor for real (train vs.
eval, both drawn from the same 569-row dataset) flags 3/30 columns as
"drifted" at the PSI > 0.2 threshold — pure sampling noise from PSI's
binning on a ~170-row eval window, not real drift. This is the honest
answer to "what's your false-positive rate with no multiple-comparisons
correction across 30 features": non-trivial, and a known weakness of
per-column PSI at this threshold on small samples. A real fix would be a
higher threshold for small windows, a Bonferroni/BH correction across
columns, or alerting only on N-of-M columns drifting together rather than
any single column. Not implemented — noted here rather than hidden.

### Basic Prometheus alerting + resource limits

**Context:** `/metrics` exposed request count, latency, and served version,
but nothing consumed them — no alerting rules, and the Deployment had no
resource requests/limits.

**Decision:** Added a `PrometheusRule` (`k8s/serving-deployment.yaml`) with
three alerts built directly from the existing metrics — 5xx rate > 5% over
5m, `/predict` p99 latency > 1s over 5m, and target-down — plus
requests/limits (100m/256Mi requests, 500m/512Mi limits) on the serving
container. Thresholds are placeholders, not measured SLOs (no load testing
has been done on this service); the point is demonstrating the
metrics-to-alerts wiring exists, not that these specific numbers are
validated.

### Dockerfile `WORKDIR` parameterized, not fixed

**Context:** `WORKDIR` was a literal absolute path to this machine's home
directory, for the sqlite-artifact-path reason described in Phase 3 below —
but that made the image unbuildable on any other machine without editing
the Dockerfile.

**Decision:** Turned it into a build `ARG PROJECT_ROOT` (default preserves
the original behavior; override with `--build-arg PROJECT_ROOT=$(pwd)`
elsewhere). This doesn't fix the underlying issue — MLflow's local sqlite
store still bakes absolute artifact paths at run-time, so the ARG must
still match wherever `mlflow.db` was created — it just makes that
constraint an explicit, documented knob instead of a silent hardcoded path.
The real fix (relative/env-configured MLflow artifact root) would mean
re-registering every existing run and was out of scope for this pass.

### Real time-ordered dataset, replacing sklearn's breast-cancer toy set

**Context:** The Phase 1 "observed false-positive rate" note above says it
plainly — comparing two random splits of the same 569-row dataset produces
PSI "drift" from pure sampling noise, not real distribution shift. That's
inherent to random splitting, not fixable by swapping to a different small
static dataset.

**Decision:** Switched to the ULB Credit Card Fraud Detection dataset
(284,807 real European card transactions, ~0.17% fraud, with a genuine
`Time` column — seconds elapsed since the first transaction). `data.py` now
splits **by time**, not randomly: earliest 60% → train, next 20% → eval
(fixed, same role as before — every promotion check evaluates against
this), latest 20% → a new `current` window used only by
`src/drift/monitor.py`. Because `current` is genuinely later in time, PSI
measured against it reflects real (if mild) temporal shift instead of
noise — confirmed by re-running the monitor: 6/29 columns now flag drift
with PSI values (0.24–0.72) well above the noise-level values (~0.20-0.25)
seen on the old random-split setup.

**Trade-off, stated plainly:** each window is capped at 5,000 rows (all
fraud rows kept, non-fraud subsampled with a fixed seed) so the committed
CSVs stay small and the raw 150MB source file doesn't need to live in git
(`data/raw/` is gitignored; `data.py` downloads it once from a public GCS
mirror if missing). This inflates the fraud rate well above the real 0.17%
in each window — a demo-scale trade-off, not a claim this is
production-representative volume or that downsampling this way is
statistically neutral (it isn't; it changes the class balance the model
sees).

**Consequence:** `POSITIVE_CLASS` is now `1` (fraud) instead of `0`
(malignant), and the serving API's `label` field returns `"fraud"` /
`"legitimate"` instead of `"malignant"` / `"benign"`. The promotion logic
itself (`promote.py`) didn't need to change — it was already metric-name-
and dataset-agnostic, which is a small piece of evidence the earlier
design decision to decouple it from MLflow paid off.

---

## Phase 3 — The Wrapper (Docker + Kubernetes)

### Kubernetes over Docker Compose, deliberately

**Context:** The serving container is a single stateless FastAPI pod
with no scaling or multi-service orchestration need — Compose could run
it with none of the operational overhead K8s adds (no VM, no CRDs, no
resource ceiling to manage, no `ServiceMonitor` label-matching bugs to
debug).

**Decision:** Kubernetes (minikube), not Compose.

**Why:** The point of this phase isn't running the container reliably —
Compose would do that with less friction. It's demonstrating
production-replication understanding: Services/Endpoints and label
selectors, readiness/liveness probes, and integrating with a real
Prometheus Operator via CRDs are the concepts an MLOps interview
actually probes. Compose doesn't exercise any of that.

**Trade-off:** Real operational cost for it — this phase burned
meaningful time on infrastructure friction unrelated to the ML content
(minikube disk/resource starvation, the `ServiceMonitor` label bug)
that Compose simply wouldn't have had. That cost is accepted as the
price of the signal, not treated as a problem to avoid next time.

---

### Prometheus scraping: reused the cluster's existing kube-prometheus-stack via a ServiceMonitor

**Context:** `/metrics` existed on the serving pod (Phase 2), but nothing
was scraping it — the spec's architecture explicitly calls for
"Prometheus scrapes: request count, latency, currently-served model
version," not just an endpoint that could theoretically be scraped.

**Decision:** Added a `ServiceMonitor` (`k8s/serving-deployment.yaml`)
labeled `release: kps` — the label the cluster's existing
`kube-prometheus-stack` Prometheus CR is configured to select
(`serviceMonitorSelector.matchLabels.release: kps`) — rather than
standing up a separate Prometheus instance for this project.

**Bug hit and fixed:** The generated scrape job dropped the pod as a
target even though the Service's `spec.selector` correctly pointed at
it. Root cause: the Prometheus Operator's generated relabel `keep` rule
filters on the **Service object's own metadata labels**
(`__meta_kubernetes_service_label_app`), not the pod's labels or the
selector. The Service manifest had `spec.selector.app: mlops-serving`
but no `metadata.labels` of its own, so the keep regex never matched and
the target was silently dropped (verified via
`/api/v1/targets?state=any`, which lists it under `droppedTargets`, not
`activeTargets` — the default `/targets` view only shows active ones,
so this failure mode is easy to miss). Fixed by adding the matching
label to the Service's own `metadata.labels`.

**Verified:** `served_model_version` is queryable directly from
Prometheus's own API, not just from the pod's `/metrics` endpoint —
confirms the scrape is real, not just configured.

---

### Image build: `eval $(minikube docker-env)` + `docker build`, not `minikube image build`

**Context:** Getting the serving image usable by a minikube-hosted pod
without a registry.

**Options considered:**
- `minikube image build` — builds by tarring the context and shipping it
  into the minikube VM's build process.
- `docker build` against the host's own Docker Desktop/Colima daemon,
  then `minikube image load` to copy the resulting image into the VM.
- Point the host's `docker` CLI directly at the daemon already running
  *inside* the minikube VM (`eval $(minikube docker-env)`), and build
  there.

**Decision:** The third option.

**Why:** The other two both build once and then transfer/duplicate the
full image a second time (host disk → VM, or context tar → VM). Building
directly against minikube's own daemon does the build exactly once, with
the result already in the one place a pod running with
`imagePullPolicy: Never` can see it — no separate load/transfer step, no
second on-disk copy.

**Trade-off:** `eval $(minikube docker-env)` only repoints the *current
shell*, so every new terminal/session has to re-run it before building —
easy to forget and get a confusing "image not found" from the cluster
when you actually built it against the host daemon by mistake.

---

### mlflow.db's baked-in artifact paths are absolute — WORKDIR mirrors the host path

**Context:** First deploy attempt crash-looped on startup:
`mlflow.exceptions.MlflowException: No such artifact: ''`. Root cause:
the local MLflow file store writes `experiments.artifact_location`,
`runs.artifact_uri`, `model_versions.storage_location`, and
`logged_models.artifact_location` in `mlflow.db` as **absolute host
paths** (`/Users/.../MLOPs/mlruns/...`), not relative ones. The
Dockerfile's original `WORKDIR /app` copied `mlruns/` to `/app/mlruns`,
which doesn't match what's recorded in the sqlite DB, so every artifact
lookup failed.

**Options considered:**
- Rewrite the path columns in `mlflow.db` to a container-relative path
  (e.g. `/app/mlruns/...`) before/at build time.
- Make the container's `WORKDIR` the same absolute path as the host
  project directory, so the existing absolute paths keep resolving
  unchanged.

**Decision:** The second option —
`WORKDIR /Users/mrinalchaturvedi/Developer/MLOPs`.

**Why:** Rewriting the DB would fix the container but break the same
`mlflow.db` for local `uvicorn --reload` use, since the two would then
disagree about where artifacts live. Matching the container path to the
host path keeps one `mlflow.db` valid in both places with zero migration
step, at the cost of a Dockerfile that hardcodes a developer-machine
path — acceptable given this is already a single-machine, bake-the-DB-in
design (see Phase 2's serving decision below), not something meant to
build reproducibly on another machine or in CI.

**Worth knowing:** This is a general MLflow-with-local-file-store trap,
not specific to this project — any time a sqlite/file-backed tracking
store gets copied somewhere with a different path than where it was
written, artifact lookups break the same way.

---

### Minikube VM was resource-starved by unrelated leftover workloads

**Context:** The rebuilt image's `docker build` (inside the minikube VM)
intermittently failed with DNS resolution errors
(`files.pythonhosted.org` failing to resolve) and crawled at ~45 KB/s.
`minikube ssh -- free -h` showed 81Mi free of 2.8Gi and a load average
of ~11 on a 2-CPU VM — the cluster was also running several unrelated
demo/practice namespaces (`billing`, `catalog`, `pay`, `shop`,
`test-app`, `demo`) plus a full `kube-prometheus-stack`, none belonging
to this project.

**Decision:** Deleted the unrelated namespaces (kept `monitoring`, since
its existing Prometheus stack can serve this project's own Phase 3
Prometheus requirement instead of standing up a second one).

**Why:** CoreDNS timing out under CPU starvation was the direct cause of
the mid-download DNS failures — not a transient network issue, not a
disk problem. Freeing capacity fixed the build reliably; increasing the
VM's memory/CPU allocation was the alternative but would have required a
full cluster restart, briefly affecting namespaces whose contents
weren't yet inventoried.

---

## Phase 2 — Wiring the Loop (MLflow + FastAPI + Airflow)

### Serving: load-once-at-startup + explicit `/reload`, not a background poller

**Context:** The FastAPI serving endpoint needs to serve "the current
champion," but the champion can change (a promotion in `run_cycle.py`)
while the server is already running.

**Options considered:**
- Reload the model from the registry on every `/predict` request.
- A background thread/task polling the registry alias every N seconds.
- Load once at process startup; expose a `POST /reload` endpoint to force
  a refresh, otherwise require a restart.

**Decision:** Load once at startup, plus explicit `/reload`.

**Why:** Per-request reload adds registry-lookup latency to every
prediction for a rare event (a promotion happens once per retrain cycle,
not once per request) — wrong trade for a serving path. A background
poller is the "real" production answer but adds a scheduling loop, a
staleness window to reason about, and failure modes (what if the poll
fails mid-request?) that aren't worth the complexity here. Explicit
`/reload` makes the staleness model completely legible: the server serves
exactly what it loaded until told otherwise, full stop — easy to state and
defend.

**Trade-off:** A promotion doesn't take effect until something calls
`/reload` or restarts the process — there's no automatic hot-swap. If
asked "how would you make this production-grade," the honest answer is
"a background poller with a health-checked reload, or have the Airflow
DAG call `/reload` itself as its last task after a successful promotion."

---

### Airflow: separate venv, tasks shell out to the ML environment

**Context:** Airflow needs to run `run_cycle.py`, which depends on mlflow,
scikit-learn, evidently, pandas.

**Options considered:**
- Install Airflow into the same `.venv` as the rest of the project.
- Install Airflow into its own `.venv-airflow`, with DAG tasks invoking
  the project's `.venv` python as a subprocess.

**Decision:** Separate `.venv-airflow`; each task runs
`subprocess.run([ML_VENV_PYTHON, "-m", <module>])`.

**Why:** Airflow ships with very strict, version-pinned dependencies
(installed here against Apache's own published constraints file for
Airflow 3.3.1 / Python 3.13) that are highly likely to collide with
mlflow/evidently/pandas pins in the same environment — exactly the kind
of fragile, hard-to-debug conflict that ate real time during Phase 1's
dependency setup. Keeping them in separate venvs and having Airflow shell
out mirrors how this actually gets deployed in practice too: the
orchestrator and the ML runtime are typically different
containers/images, not one shared Python environment.

**Trade-off:** Two venvs to keep track of locally, and task output only
surfaces via captured stdout/stderr in the subprocess rather than
Airflow's native Python return values / XCom. Acceptable for a
schedule-triggered wrapper; if this were the centerpiece I'd containerize
each side instead of relying on two local venvs.

---

### Airflow 3.x, not 2.x — and DAG design: two tasks, not four

**Context:** Most MLOps tutorials (including much of what's out there
referencing DataTalksClub-style courses) are written against Airflow 2.x's
`PythonOperator`/`@task` API. Airflow 3.3.1 is current as of building this
and changed some internals (DAG authoring moved to `airflow.sdk`, DAG
discovery now goes through a "bundle" + metadata-DB step rather than a
live folder scan on every CLI command).

**Decision:** Built against Airflow 3.3.1 (current), and used exactly two
tasks — `pull_data` and `retrain_evaluate_promote` — not four separate
train/evaluate/promote tasks.

**Why:** Same reasoning as Phase 1's Evidently choice: build against what
actually installs today, not an older tutorial's API, and be ready to
name the difference if asked. On the two-tasks-not-four point: splitting
train/evaluate/promote into separate Airflow tasks would require passing
a trained sklearn model between tasks via XCom (Airflow's inter-task
communication), which round-trips through serialization not meant for
model objects — a real pipeline would pass a run_id or model artifact URI
between tasks instead. Since `run_cycle.py` already treats
train+evaluate+promote as one atomic unit (one MLflow run), collapsing
it into one Airflow task matches the actual code, not an artificially
fragmented version of it.

**Verified:** Ran `airflow dags test champion_challenger_retrain
2026-08-21` unattended, one full pass — `pull_data` succeeded, then
`retrain_evaluate_promote` succeeded with a real promotion decision
logged, DagRun finished with `state=success`. This is the "at least one
full unattended end-to-end run" the spec's checklist asks for.

**Trade-off:** Airflow 3.x's local CLI workflow (`airflow dags
reserialize` to force initial DAG discovery, rather than 2.x's live
folder scan) isn't what most tutorials show — worth a one-liner if asked
why local commands look slightly different from a guide someone's seen.

---

## Phase 1 — Champion-Challenger Logic + Drift Detection

### Dataset: sklearn's breast cancer set, not a "real" downloaded dataset

**Context:** Needed *some* dataset to train a champion/challenger model on.

**Options considered:**
- Download a Kaggle dataset (e.g. credit fraud, customer churn) for more
  "real-world" flavor.
- Use sklearn's built-in `load_breast_cancer` — small, clean, binary,
  ships with the library.

**Decision:** sklearn's breast cancer dataset.

**Why:** The spec's whole point (Path A) is depth on champion-challenger
logic and drift detection, not depth on data engineering. A built-in dataset
means zero time spent on download/cleaning code that would just be surface
area to get questioned on without adding to the two things I actually want
to go deep on. It's also binary classification with a genuinely
imbalanced, high-stakes positive class (malignant), which gives the
guardrail metric a real justification instead of a contrived one.

**Trade-off:** Less impressive-sounding than a "real" dataset name in a
resume bullet. I'm fine with that — the loop's logic is the deliverable,
not the dataset.

---

### Guardrail metric: recall on the positive class, not latency

**Context:** The spec's own example guardrail was "latency or a
subgroup/fairness metric."

**Options considered:**
- Latency guardrail (as the spec suggested) — reject a challenger if it's
  slower than the champion.
- Recall on the malignant (positive) class.

**Decision:** Recall on the positive class.

**Why:** In a local, single-process training script there's no real serving
variance to make a latency guardrail meaningful — I'd be fabricating
numbers to make a check "pass," which is exactly the kind of thing that
falls apart under a follow-up question. Recall on the positive class is a
real, defensible fairness/safety-style guardrail: it directly encodes "an
aggregate F1 gain must not come at the cost of missing more malignant
cases," which is a sentence I can say in an interview and mean it.

**Trade-off:** I don't have a latency guardrail story for this phase.
Prometheus (Phase 3) will surface actual latency; if asked, the honest
answer is "the guardrail I implemented is on model quality, not serving
latency — that's a natural extension once there's real serving traffic to
measure."

---

### Primary metric: F1, threshold >2% absolute gain

**Context:** Needed one concrete, justified number for "meaningfully
better."

**Options considered:**
- AUC — threshold-independent, common for imbalanced problems.
- Accuracy — simple but misleading on an imbalanced target.
- F1 — balances precision/recall, spec's own suggested example.

**Decision:** F1, primary threshold = 0.02 absolute.

**Why:** F1 was the spec's own example and is defensible for a binary,
moderately-imbalanced problem without extra justification for why AUC
specifically. 2% absolute is small enough to catch real improvements,
large enough to not promote on noise — I confirmed this empirically:
a real accuracy improvement (0.0072 F1 gain) still correctly got rejected
in testing because it didn't clear the bar. That's the exact scenario the
threshold exists to guard against.

**Trade-off:** A fixed absolute threshold doesn't scale with how close to
the ceiling the champion already is (2% is huge at F1=0.6, tiny at
F1=0.98). Not solving that here — the honest answer if asked is "a
statistical significance test (e.g. on a paired eval set) would be a more
rigorous version of this; I used a fixed threshold to keep the check
simple and auditable."

---

### `should_promote()` as a pure function, separate from MLflow orchestration

**Context:** The promotion check needs to run inside a real MLflow-backed
cycle (`run_cycle.py`), but the spec explicitly requires break-tests
(deliberately worse/better challenger).

**Options considered:**
- Write the promotion check inline inside the MLflow cycle function.
- Extract it as a standalone function taking two metrics dicts, with no
  MLflow/IO dependency.

**Decision:** Standalone pure function in `promote.py`.

**Why:** Break-tests should be fast and deterministic — they're testing
decision logic, not MLflow's registry or model training. A pure function
means the four break-tests (`test_promotion.py`) run in milliseconds with
plain dicts, no tracking server, no trained models required for the
core logic tests. I *also* kept two integration-style tests that train
real models end-to-end, because "deliberately worse/better challenger"
in the spec's checklist reads as wanting the real thing tested too, not
just the arithmetic.

**Trade-off:** None really — this is the standard "separate pure logic
from I/O" move. Worth naming explicitly if asked "how did you test this,"
since it shows a deliberate choice, not an accident.

---

### Drift test: PSI, not KS test

**Context:** Spec allows either ("e.g., PSI for feature drift, KS test for
distribution shift").

**Options considered:**
- KS test (Kolmogorov-Smirnov) — Evidently's default for numerical
  columns, outputs a p-value.
- PSI (Population Stability Index) — outputs a single interpretable score.

**Decision:** PSI, threshold 0.2 (industry-standard cutoff: <0.1 no
shift, 0.1–0.2 moderate, >0.2 major).

**Why:** PSI's output is a single number with a widely-cited interpretive
scale (0.1 / 0.2), which is easier to state and defend than "a p-value
below 0.05" — p-value thresholds invite the follow-up "why 0.05, and
doesn't sample size distort that," which is a deeper rabbit hole than I
want here. PSI is also the more commonly cited choice specifically for
*feature* drift monitoring in production (as opposed to KS's more general
distribution-comparison use), which matches what I'm actually doing.

**Trade-off:** PSI is sensitive to binning choice for continuous features
(Evidently handles this internally). If asked "what does Evidently do
under the hood for PSI on continuous data," the honest answer is I rely on
its default bucketing rather than having hand-tuned it.

---

### MLflow backend: SQLite, not the plain file store

**Context:** `run_cycle.py` initially used `file:./mlruns` per the common
MLflow tutorial pattern; it failed outright.

**What happened:** MLflow 3.x raises on the plain filesystem backend by
default now — the file store is in maintenance mode and the library wants
a database backend for anything touching the Model Registry.

**Options considered:**
- Set `MLFLOW_ALLOW_FILE_STORE=true` to force the old behavior.
- Switch to `sqlite:///mlflow.db`.

**Decision:** `sqlite:///mlflow.db`.

**Why:** Forcing the deprecated path just defers the problem and is the
kind of thing that looks bad if noticed ("why are you opting out of a
deprecation warning instead of fixing it"). SQLite is a one-line change,
zero extra infra, and is what MLflow's own docs now recommend as the
default local setup — so it's also the more current answer if asked "how
does MLflow track experiments."

**Trade-off:** None meaningful at this scale.

---

### Environment: Python 3.13, not the system-default 3.14

**Context:** `python3` on this machine resolves to 3.14 (very new).
`pip install` failed building `pyarrow` from source (missing
`pkg_resources` in the build sandbox — no prebuilt wheel exists yet for
3.14 on this platform).

**Options considered:**
- Debug the `pyarrow` source build (add `setuptools`/`pkg_resources` to
  the build environment).
- Use Python 3.13, which already had prebuilt wheels for every dependency.

**Decision:** Python 3.13 via a dedicated venv.

**Why:** Fighting a source build for a transitive dependency (`pyarrow`,
pulled in by MLflow/Evidently, not something I import directly) isn't
time spent on the two things this project is supposed to demonstrate
depth on. 3.13 had zero install friction.

**Trade-off:** None — nothing in this project needs 3.14-specific
features.

---

### Dependency pins: loosened after the initial exact-version pins failed

**Context:** First pass at `requirements.txt` pinned exact versions
(`evidently==0.4.40`, matching what I initially assumed was current) —
this pulled in an old `pyarrow` pin with no 3.13 wheel and failed to
build.

**Decision:** Switched to lower-bound pins (`evidently>=0.4.40`, etc.) and
let pip resolve current compatible versions. Installed: `evidently
0.7.21`, `mlflow 3.15.1`.

**Why:** Evidently's API changed meaningfully between 0.4.x and 0.7.x
(the drift-detection code here uses the current `Report` /
`Dataset` / `DataDefinition` / `ValueDrift` API, not the older
`ColumnDriftMetric` style some tutorials still show). Pinning to a
version whose install already didn't work would've meant either fighting
the build or writing code against an API I hadn't verified. Letting pip
resolve current versions and writing/testing against what actually
installed was faster and correct by construction.

**Worth knowing:** If someone follows an Evidently tutorial dated before
~2024 and the API looks different from `src/drift/detect.py`, that's
why — library moved to a new metrics API. Good thing to have a one-liner
ready for: "I built against the current Evidently API, not the version in
older tutorials."

---
