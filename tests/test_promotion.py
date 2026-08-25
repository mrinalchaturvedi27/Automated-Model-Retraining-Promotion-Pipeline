from sklearn.dummy import DummyClassifier

from src.champion_challenger.data import load_eval_set, load_train_set
from src.champion_challenger.evaluate import evaluate
from src.champion_challenger.promote import should_promote
from src.champion_challenger.train import train_model

CHAMPION_METRICS = {"f1": 0.90, "recall": 0.88}


def test_worse_challenger_not_promoted():
    challenger = {"f1": 0.85, "recall": 0.88}
    decision = should_promote(CHAMPION_METRICS, challenger)
    assert decision.promote is False


def test_better_challenger_promoted():
    challenger = {"f1": 0.94, "recall": 0.89}
    decision = should_promote(CHAMPION_METRICS, challenger)
    assert decision.promote is True


def test_guardrail_blocks_promotion_despite_primary_gain():
    challenger = {"f1": 0.97, "recall": 0.80}
    decision = should_promote(CHAMPION_METRICS, challenger)
    assert decision.promote is False
    assert "guardrail" in decision.reason.lower()


def test_marginal_primary_gain_not_promoted():
    challenger = {"f1": 0.905, "recall": 0.88}
    decision = should_promote(CHAMPION_METRICS, challenger)
    assert decision.promote is False


def test_real_worse_model_not_promoted():
    """Deliberately worse challenger, on real data: confirm it does NOT promote."""
    X_train, y_train = load_train_set()
    X_eval, y_eval = load_eval_set()

    champion = train_model(X_train, y_train)
    champion_metrics = evaluate(champion, X_eval, y_eval)

    worse_challenger = DummyClassifier(strategy="most_frequent")
    worse_challenger.fit(X_train, y_train)
    challenger_metrics = evaluate(worse_challenger, X_eval, y_eval)

    decision = should_promote(champion_metrics, challenger_metrics)
    assert decision.promote is False


def test_real_better_model_promoted():
    """Deliberately better challenger, on real data: confirm it DOES promote."""
    X_train, y_train = load_train_set()
    X_eval, y_eval = load_eval_set()

    weak_champion = DummyClassifier(strategy="most_frequent")
    weak_champion.fit(X_train, y_train)
    champion_metrics = evaluate(weak_champion, X_eval, y_eval)

    challenger = train_model(X_train, y_train)
    challenger_metrics = evaluate(challenger, X_eval, y_eval)

    decision = should_promote(champion_metrics, challenger_metrics)
    assert decision.promote is True
