from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .data import POSITIVE_CLASS


def evaluate(model, X_eval, y_eval) -> dict:
    """Primary metric: f1. Guardrail metric: recall.

    Both computed on the fraud (positive) class — an improvement in overall
    F1 must not come at the cost of missing more fraudulent transactions.
    """
    preds = model.predict(X_eval)
    return {
        "f1": f1_score(y_eval, preds, pos_label=POSITIVE_CLASS),
        "recall": recall_score(y_eval, preds, pos_label=POSITIVE_CLASS),
        "precision": precision_score(y_eval, preds, pos_label=POSITIVE_CLASS, zero_division=0),
        "accuracy": accuracy_score(y_eval, preds),
    }
