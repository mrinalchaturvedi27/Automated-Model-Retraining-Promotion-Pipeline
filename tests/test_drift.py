import numpy as np
import pandas as pd

from src.drift.detect import detect_drift


def test_stable_data_no_false_positive():
    rng = np.random.default_rng(0)
    reference = pd.DataFrame({"f1": rng.normal(0, 1, 1000)})
    current = pd.DataFrame({"f1": rng.normal(0, 1, 1000)})

    result = detect_drift(reference, current, column="f1")
    assert result.drift_detected is False


def test_shifted_data_triggers_drift():
    rng = np.random.default_rng(0)
    reference = pd.DataFrame({"f1": rng.normal(0, 1, 1000)})
    current = pd.DataFrame({"f1": rng.normal(3, 1, 1000)})

    result = detect_drift(reference, current, column="f1")
    assert result.drift_detected is True
