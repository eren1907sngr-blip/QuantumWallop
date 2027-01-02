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

#: Risk levels: "high" is the riskiest 0.5% of past transactions, "elevated" the riskiest 5%. Where fraud is more
#: common than that, the shares grow with it (half the fraud rate, 1.5 times the fraud rate).
LEVEL_SHARES = {"high": (0.005, 0.5), "elevated": (0.05, 1.5)}
#: Upper limits of the cut-offs, also used for models published without measured ones.
PLAIN_CUTOFFS = {"high": 0.7, "elevated": 0.4}


def risk_cutoffs(y_val: Sequence[int], probs: Sequence[float]) -> dict[str, dict[str, float]]:
    """Score cut-offs for the risk levels, from validation transactions the model did not train on.

    A fixed cut-off such as 0.7 says little: with rare fraud, a score of 0.05 can already be among the riskiest 1%.
    Returns ``{"high": {"cutoff": p, "share": s, "fraud_caught": r}, "elevated": {...}}``.
    """
    y, p = np.asarray(y_val).astype(int), np.asarray(probs, dtype=float)
    out = {}
    for level, (least, times) in LEVEL_SHARES.items():
        share = min(0.5, max(least, times * float(y.mean())))
        # Never stricter than the plain reading of a probability: later fraud often scores lower than fraud seen so far.
        cutoff = min(float(np.quantile(p, 1 - share)), PLAIN_CUTOFFS[level])
        out[level] = {"cutoff": cutoff, "share": float((p >= cutoff).mean()),
                      "fraud_caught": float((p[y == 1] >= cutoff).mean()) if y.any() else float("nan")}
    return out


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
