"""Business-facing metrics for fraud models.

A fraud team can only review a small share of transactions. ``fraud_caught_at_alert_rates``
answers the question they actually ask: "if we review the riskiest X% of transactions,
what share of all fraud do we catch?" (recall at a fixed alert rate).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

#: Alert rates reported by default: review the top 0.5%, 1% and 5% riskiest transactions.
ALERT_RATES = (0.005, 0.01, 0.05)


def rate_label(rate: float) -> str:
    """0.005 -> '0.5%', 0.01 -> '1%'."""
    return f"{rate * 100:g}%"


def fraud_caught_at_alert_rates(y_true: Sequence[int], scores: Sequence[float],
                                rates: Sequence[float] = ALERT_RATES) -> dict[str, float]:
    """Share of all fraud found in the top ``rate`` fraction of transactions, by score.

    Returns ``{"0.5%": recall, "1%": recall, ...}``; NaN when there is no fraud in ``y_true``.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    order = np.argsort(-s, kind="stable")
    total = y.sum()
    out = {}
    for rate in rates:
        k = max(1, int(round(rate * len(y))))
        out[rate_label(rate)] = float(y[order[:k]].sum() / total) if total else float("nan")
    return out
