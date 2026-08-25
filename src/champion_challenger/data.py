"""Fixed, versioned train/eval/current split — a real time-ordered dataset,
not a random split of one static sample.

Source: the ULB Credit Card Fraud Detection dataset (284,807 European card
transactions over 2 days, 492 fraud). `Time` is seconds elapsed since the
first transaction — a genuine chronological axis, unlike the previous
sklearn breast-cancer dataset this project started with (see DECISIONS.md,
Phase 4, "Real time-ordered dataset").

We split by TIME, not randomly:
  - train:   earliest 60% of transactions  — what the model is trained on.
  - eval:    the next 20%, fixed            — every promotion check in this
             project evaluates against this file, never training data or a
             moving window (same rule as before, just on real time order).
  - current: the latest 20%                 — stands in for "a recent batch
             of live traffic" for drift monitoring (src/drift/monitor.py).
             Because it's really later in time, drift measured against it
             is a real chronological-shift signal, not the sampling noise
             you get from comparing two random splits of the same
             distribution.

The raw ~284k-row / 150MB file (data/raw/creditcard.csv) is not committed —
it's downloaded once into a gitignored path. What IS committed are the
resulting fixed, versioned split files below, so `load_*_set()` never
depends on network access at run time. Each window is stratified-capped at
MAX_ROWS_PER_WINDOW to keep those committed CSVs small; all fraud rows in a
window are kept (fraud is ~0.17% of the source), and non-fraud rows are
subsampled with a fixed seed. This inflates the fraud rate above the
real-world 0.17% — an explicit, documented trade-off for a small demo
project, not a claim that this is production-representative volume.
"""
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_PATH = RAW_DIR / "creditcard.csv"
RAW_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"

TRAIN_SET_PATH = DATA_DIR / "train_set.csv"
EVAL_SET_PATH = DATA_DIR / "eval_set.csv"
CURRENT_SET_PATH = DATA_DIR / "current_set.csv"
SPLIT_VERSION_PATH = DATA_DIR / "SPLIT_VERSION.txt"

RANDOM_SEED = 42
# Fraud (Class == 1) is the rare, high-stakes class we care about not
# missing — the direct analogue of the previous dataset's "malignant".
POSITIVE_CLASS = 1
MAX_ROWS_PER_WINDOW = 5000

TRAIN_FRACTION = 0.6
EVAL_FRACTION = 0.2
# remaining ~0.2 is the "current" window


def _hash_df(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values).hexdigest()


def _download_raw() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW_PATH.exists():
        urlretrieve(RAW_URL, RAW_PATH)


def _subsample_window(df: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    """Keep every fraud row; cap non-fraud rows to fit max_rows. Fixed seed
    for reproducibility."""
    fraud = df[df["Class"] == POSITIVE_CLASS]
    non_fraud = df[df["Class"] != POSITIVE_CLASS]
    non_fraud_budget = max(max_rows - len(fraud), 0)
    if len(non_fraud) > non_fraud_budget:
        non_fraud = non_fraud.sample(n=non_fraud_budget, random_state=seed)
    return pd.concat([fraud, non_fraud]).sort_values("Time").reset_index(drop=True)


def build_and_save_splits() -> None:
    _download_raw()
    raw = pd.read_csv(RAW_PATH).sort_values("Time").reset_index(drop=True)

    n = len(raw)
    train_end = int(n * TRAIN_FRACTION)
    eval_end = train_end + int(n * EVAL_FRACTION)

    train_raw = raw.iloc[:train_end]
    eval_raw = raw.iloc[train_end:eval_end]
    current_raw = raw.iloc[eval_end:]

    train_df = _subsample_window(train_raw, MAX_ROWS_PER_WINDOW, RANDOM_SEED).drop(columns=["Time"])
    eval_df = _subsample_window(eval_raw, MAX_ROWS_PER_WINDOW, RANDOM_SEED + 1).drop(columns=["Time"])
    current_df = _subsample_window(current_raw, MAX_ROWS_PER_WINDOW, RANDOM_SEED + 2).drop(columns=["Time"])

    for df in (train_df, eval_df, current_df):
        df.rename(columns={"Class": "target"}, inplace=True)

    DATA_DIR.mkdir(exist_ok=True)
    train_df.to_csv(TRAIN_SET_PATH, index=False)
    eval_df.to_csv(EVAL_SET_PATH, index=False)
    current_df.to_csv(CURRENT_SET_PATH, index=False)

    SPLIT_VERSION_PATH.write_text(
        f"train_set_sha256={_hash_df(train_df)} rows={len(train_df)} fraud={int((train_df['target'] == POSITIVE_CLASS).sum())}\n"
        f"eval_set_sha256={_hash_df(eval_df)} rows={len(eval_df)} fraud={int((eval_df['target'] == POSITIVE_CLASS).sum())}\n"
        f"current_set_sha256={_hash_df(current_df)} rows={len(current_df)} fraud={int((current_df['target'] == POSITIVE_CLASS).sum())}\n"
        f"random_seed={RANDOM_SEED}\n"
        f"source=ULB Credit Card Fraud Detection dataset, split by Time (chronological, not random)\n"
    )


def _load(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    if not path.exists():
        build_and_save_splits()
    df = pd.read_csv(path)
    return df.drop(columns=["target"]), df["target"]


def load_train_set() -> tuple[pd.DataFrame, pd.Series]:
    return _load(TRAIN_SET_PATH)


def load_eval_set() -> tuple[pd.DataFrame, pd.Series]:
    return _load(EVAL_SET_PATH)


def load_current_window() -> tuple[pd.DataFrame, pd.Series]:
    """The latest time window — stand-in for recent live traffic, used only
    by drift monitoring (never for promotion checks)."""
    return _load(CURRENT_SET_PATH)


if __name__ == "__main__":
    build_and_save_splits()
    print(f"Wrote {TRAIN_SET_PATH}, {EVAL_SET_PATH}, {CURRENT_SET_PATH}")
