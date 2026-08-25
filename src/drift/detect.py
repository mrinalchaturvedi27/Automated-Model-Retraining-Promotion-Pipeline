"""Feature drift detection using PSI (Population Stability Index).

PSI is chosen because it directly quantifies how much a feature's
distribution has shifted between a reference window and a current window,
without assuming a particular distribution shape — it works uniformly
across all the numeric tabular features in this project.

Threshold: PSI > 0.2 is flagged as drift. This is the standard industry
cutoff (PSI < 0.1: no significant shift, 0.1-0.2: moderate shift worth
watching, > 0.2: major shift requiring investigation).
"""
from dataclasses import dataclass

import pandas as pd
from evidently import Dataset, DataDefinition, Report
from evidently.metrics import ValueDrift

PSI_THRESHOLD = 0.2


@dataclass
class DriftResult:
    column: str
    psi: float
    drift_detected: bool


def detect_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    column: str,
    threshold: float = PSI_THRESHOLD,
) -> DriftResult:
    dd = DataDefinition()
    ref_ds = Dataset.from_pandas(reference[[column]], data_definition=dd)
    cur_ds = Dataset.from_pandas(current[[column]], data_definition=dd)

    report = Report(metrics=[ValueDrift(column=column, method="psi")])
    result = report.run(reference_data=ref_ds, current_data=cur_ds).dict()
    psi = float(result["metrics"][0]["value"])

    return DriftResult(column=column, psi=psi, drift_detected=bool(psi > threshold))


def detect_drift_all_columns(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    threshold: float = PSI_THRESHOLD,
) -> list[DriftResult]:
    return [detect_drift(reference, current, col, threshold) for col in reference.columns]
