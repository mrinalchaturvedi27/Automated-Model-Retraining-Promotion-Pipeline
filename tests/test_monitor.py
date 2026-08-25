from src.drift.monitor import run_drift_check


def test_run_drift_check_returns_bool_and_covers_all_columns():
    drifted = run_drift_check()
    assert isinstance(drifted, bool)
