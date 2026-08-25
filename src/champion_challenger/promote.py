"""The champion-challenger promotion check.

Primary metric: f1 — challenger must beat champion by more than
PRIMARY_THRESHOLD (absolute) to promote.

Guardrail metric: recall — challenger must not regress champion's recall by
more than GUARDRAIL_THRESHOLD (absolute), regardless of primary metric gain.
This exists so a challenger can't trade away sensitivity to the positive
(malignant) class in exchange for a better aggregate F1.
"""
from dataclasses import dataclass

PRIMARY_METRIC = "f1"
PRIMARY_THRESHOLD = 0.02
GUARDRAIL_METRIC = "recall"
GUARDRAIL_THRESHOLD = 0.02


@dataclass
class PromotionDecision:
    promote: bool
    reason: str


def should_promote(
    champion_metrics: dict,
    challenger_metrics: dict,
    primary_metric: str = PRIMARY_METRIC,
    primary_threshold: float = PRIMARY_THRESHOLD,
    guardrail_metric: str = GUARDRAIL_METRIC,
    guardrail_threshold: float = GUARDRAIL_THRESHOLD,
) -> PromotionDecision:
    primary_gain = challenger_metrics[primary_metric] - champion_metrics[primary_metric]
    guardrail_drop = champion_metrics[guardrail_metric] - challenger_metrics[guardrail_metric]

    if guardrail_drop > guardrail_threshold:
        return PromotionDecision(
            False,
            f"REJECTED: guardrail '{guardrail_metric}' regressed by {guardrail_drop:.4f} "
            f"(limit {guardrail_threshold}), regardless of '{primary_metric}' gain.",
        )

    if primary_gain > primary_threshold:
        return PromotionDecision(
            True,
            f"PROMOTED: primary metric '{primary_metric}' improved by {primary_gain:.4f} "
            f"(> threshold {primary_threshold}); guardrail '{guardrail_metric}' held "
            f"(drop {guardrail_drop:.4f} <= {guardrail_threshold}).",
        )

    return PromotionDecision(
        False,
        f"REJECTED: primary metric '{primary_metric}' improved by only {primary_gain:.4f} "
        f"(<= threshold {primary_threshold}).",
    )
