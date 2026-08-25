"""Standalone drift check: run PSI across all features and log the result.

Schedule-triggered, not wired to gate or trigger retraining — see
DECISIONS.md and mlops-platform-project-spec.md's "Is retraining triggered
by drift or schedule?" answer. This closes the other half of that answer:
"drift detection runs and logs separately" previously had no runnable
entrypoint. This script is that entrypoint.

Reference window: the fixed train split (what the current champion was
trained on). Current window: `load_current_window()` — the latest,
chronologically distinct time slice of the source dataset (see
DECISIONS.md, Phase 4), standing in for a batch of recent live traffic.
There's still no real traffic capture in this project, but because this
window is genuinely later in time rather than another random split of the
same distribution, drift measured here reflects real (if mild) temporal
shift, not pure sampling noise.

Run: python -m src.drift.monitor
"""
import logging
import sys

from src.champion_challenger.data import load_current_window, load_train_set
from src.drift.detect import detect_drift_all_columns

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("drift.monitor")


def run_drift_check() -> bool:
    X_train, _ = load_train_set()
    X_current, _ = load_current_window()

    results = detect_drift_all_columns(X_train, X_current)
    drifted = [r for r in results if r.drift_detected]

    for r in results:
        level = logging.WARNING if r.drift_detected else logging.DEBUG
        logger.log(level, "column=%s psi=%.4f drift_detected=%s", r.column, r.psi, r.drift_detected)

    if drifted:
        logger.warning(
            "DRIFT DETECTED in %d/%d columns: %s. Not auto-triggering retraining "
            "(schedule-triggered by design, see DECISIONS.md) — investigate manually.",
            len(drifted), len(results), ", ".join(r.column for r in drifted),
        )
    else:
        logger.info("No drift detected across %d columns.", len(results))

    return bool(drifted)


if __name__ == "__main__":
    any_drift = run_drift_check()
    sys.exit(1 if any_drift else 0)
