"""Turn the text columns of a transaction export into numbers the models can use.

Real exports describe a payment mostly in words: transaction type, merchant category, country, channel. Each
such column becomes one number per row, the smoothed fraud rate (as log-odds) its value had in the training
rows. Training rows are encoded with rates learned on *other* training rows (cross-fitting), so a rare value
cannot give away its own label. A column is left out when its values hardly repeat (names, card numbers, IP
addresses) or when its fraud counts look like chance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

#: A text column is used only when its values repeat: at least this many rows per distinct value on average.
MIN_ROWS_PER_VALUE = 20
#: Weight, in rows, of the overall fraud rate when estimating the rate of one value.
SMOOTHING = 20.0
#: Fraud counts this likely to arise by chance mean the column says nothing about fraud.
MAX_CHANCE = 0.01
#: A value that is fraud this often, and holds this share of all fraud, was probably filled in afterwards.
LEAK_RATE, LEAK_SHARE = 0.9, 0.1


def normalise(s: pd.Series) -> pd.Series:
    """Text values without case or outer-space differences; blanks become one value of their own."""
    return s.astype(str).str.strip().str.lower().where(s.notna(), "")


def linked_to_fraud(values: pd.Series, y: np.ndarray, seed: int = 42, draws: int = 1000) -> bool:
    """Whether fraud is spread over the values less evenly than chance would do.

    Compares the chi-square distance of the fraud counts with random draws of the same number of rows, which
    stays valid when most values have only a handful of fraud cases.
    """
    codes, _ = pd.factorize(values)
    counts = np.bincount(codes)
    expected = counts * y.mean()
    seen = np.bincount(codes, weights=y)
    random = np.random.default_rng(seed).multivariate_hypergeometric(counts, int(y.sum()), size=draws,
                                                                     method="marginals")
    distance = ((seen - expected) ** 2 / expected).sum()
    return bool((1 + (((random - expected) ** 2 / expected).sum(axis=1) >= distance - 1e-9).sum()) / (1 + draws)
                <= MAX_CHANCE)


def _log_odds_by_value(values: pd.Series, y: np.ndarray, base: float) -> pd.Series:
    g = pd.Series(y, index=values.index).groupby(values).agg(["sum", "count"])
    rate = (g["sum"] + SMOOTHING * base) / (g["count"] + SMOOTHING)
    return np.log(rate / (1 - rate))


class TextEncoder:
    """Picks the useful text columns and holds the fraud log-odds per value, from training rows only."""

    def __init__(self) -> None:
        self.columns: list[str] = []
        self.suspects: list[tuple[str, str]] = []  # (column, value) pairs that give the label away
        self._log_odds: dict[str, pd.Series] = {}
        self._base = 0.0

    def fit_transform(self, df: pd.DataFrame, y: np.ndarray, seed: int = 42, folds: int = 5) -> np.ndarray:
        """Choose among the columns of ``df``; return the cross-fitted features, shape ``(rows, columns)``."""
        rate = float(y.mean())
        folds = int(min(folds, y.sum(), len(y) - y.sum()))
        if folds < 2:
            return np.empty((len(df), 0))
        self._base = float(np.log(rate / (1 - rate)))
        splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(y, y))
        features = []
        for c in df.columns:
            values = normalise(df[c]).reset_index(drop=True)
            if not 2 <= values.nunique() <= len(values) / MIN_ROWS_PER_VALUE or not linked_to_fraud(values, y, seed):
                continue
            out = np.full(len(values), self._base)
            for fit, held_out in splits:
                known = _log_odds_by_value(values.iloc[fit], y[fit], rate)
                out[held_out] = values.iloc[held_out].map(known).fillna(self._base)
            self.columns.append(c)
            self._log_odds[c] = _log_odds_by_value(values, y, rate)
            features.append(out)
            by_value = pd.Series(y).groupby(values).agg(["sum", "mean"])
            leaks = by_value[(by_value["mean"] >= LEAK_RATE) & (by_value["sum"] >= LEAK_SHARE * y.sum())]
            self.suspects += [(c, str(v)) for v in leaks.index]
        return np.column_stack(features) if features else np.empty((len(df), 0))

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Features for other rows; a value never seen in training gets the overall fraud rate."""
        cols = [normalise(df[c]).map(self._log_odds[c]).fillna(self._base).to_numpy(dtype=float)
                for c in self.columns]
        return np.column_stack(cols) if cols else np.empty((len(df), 0))

    def notes(self) -> list[str]:
        """Warnings for the reader of a report."""
        return [f"Past rows where '{c}' is '{v or 'blank'}' are almost all fraud. If that value is only set after a "
                "fraud is found (a status or chargeback field), remove the column and run again: the results "
                "would look better than they are." for c, v in self.suspects]
