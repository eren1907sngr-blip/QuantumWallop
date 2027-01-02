"""Rank new transactions with models trained on your own labelled history.

The published models need fixed input columns, so they cannot score another company's export. Here the
QNN ensemble and gradient boosting are trained on the caller's past transactions and then rank new,
unlabelled ones as a single review list (``combine_scores``), the combination that did best in the pilot
tests. Used by the "Score CSV" tab and ``POST /api/rank``::

    ranked = rank_new(history_df, new_df).table   # new rows, riskiest first

Research demo, not financial advice. Everything runs in memory; nothing is stored.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .pilot import (
    BOOSTING_NAME,
    LABEL_CANDIDATES,
    MAX_PILOT_ROWS,
    MIN_FRAUD_PER_SPLIT,
    NO_FEATURES,
    TIME_CANDIDATES,
    PilotError,
    PreparedSplit,
    classical_models,
    coerce_numeric,
    combine_scores,
    find_column,
    impute_and_scale,
    labelled_rows,
    numeric_features,
    qnn_scores,
    text_candidates,
)
from .scoring import MAX_ROWS
from .text_columns import TextEncoder

#: One training at a time for the app, the REST API and the MCP server: small servers have one slow CPU and little
#: memory. The API and MCP refuse at once when it is taken; the app waits (``training_slot``).
TRAINING_LOCK = threading.Lock()
MAX_WAIT = 300.0  #: seconds a visitor waits for another training before the app gives up


@contextmanager
def training_slot(progress: Callable[[float, str], None] | None = None) -> Iterator[None]:
    """Wait for the single training slot, hold it while training, and say why nothing moves yet."""
    deadline = time.monotonic() + MAX_WAIT
    while not TRAINING_LOCK.acquire(timeout=1.0):
        if time.monotonic() > deadline:
            raise PilotError("The server is still training for other visitors. Try again in a few minutes.")
        if progress:
            progress(0.0, "Waiting for another training to finish")
    try:
        yield
    finally:
        TRAINING_LOCK.release()

RANK_COLUMNS = ("review_rank", "quantum_score", "boosting_score")


@dataclass
class Ranking:
    """New transactions in review order, and what the models were trained on."""

    table: pd.DataFrame  # the uploaded rows plus RANK_COLUMNS, riskiest first; the index is the input row
    n_history: int
    fraud_history: int
    features: list[str]
    notes: list[str] = field(default_factory=list)


def _match_columns(new: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """The new rows' columns under the names the history uses (case and outer spaces ignored)."""
    lower = {str(c).strip().lower(): c for c in new.columns}
    missing = [f for f in features if f.strip().lower() not in lower]
    if missing:
        raise PilotError(f"The new transactions are missing columns the history has: {', '.join(missing[:10])}"
                         + (" ..." if len(missing) > 10 else "") + ".")
    return new[[lower[f.strip().lower()] for f in features]].set_axis(features, axis=1)


def _to_numbers(new: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Numeric cells of the new rows, plus how many were blank or not numeric."""
    cols = [np.empty((len(new), 0))]
    for f in new.columns:
        col = coerce_numeric(new[f], min_share=0.0)
        cols.append(np.full(len(new), np.nan) if col is None
                    else col.replace([np.inf, -np.inf], np.nan).clip(-1e12, 1e12).to_numpy(dtype=float))
    X = np.column_stack(cols)
    return X, int(np.isnan(X).sum())


def rank_new(history: pd.DataFrame, new: pd.DataFrame, label_column: str | None = None,
             time_column: str | None = None, seed: int = 42, ensemble: int = 5, epochs: int = 4,
             progress: Callable[[float, str], None] | None = None) -> Ranking:
    """Train on every labelled row of ``history`` and put ``new`` in the order a team should review it.

    The scores are not calibrated probabilities: use them, and ``review_rank``, to compare rows of the
    same upload. The time column is left out of the features, as in the pilot.
    """
    if len(history) > MAX_PILOT_ROWS:
        raise PilotError(f"Please upload at most {MAX_PILOT_ROWS:,} past transactions.")
    if not 1 <= len(new) <= MAX_ROWS:
        raise PilotError(f"Please send between 1 and {MAX_ROWS:,} new transactions.")
    history = history.set_axis([str(c) for c in history.columns], axis=1)
    cols = list(history.columns)
    label = find_column(cols, label_column, LABEL_CANDIDATES)
    if label is None:
        raise PilotError("No label column found in the history. Name it is_fraud / fraud / label, or type its name.")
    tcol = find_column([c for c in cols if c != label], time_column, TIME_CANDIDATES)
    history, y, notes = labelled_rows(history, label)
    if min(y.sum(), len(y) - y.sum()) < 2 * MIN_FRAUD_PER_SPLIT:
        raise PilotError(f"The history needs at least {2 * MIN_FRAUD_PER_SPLIT} fraud cases and as many normal ones; "
                         f"found {int(y.sum())} fraud in {len(y):,} rows.")
    feats, dropped = numeric_features(history.drop(columns=[label] + ([tcol] if tcol else [])))
    in_new = {str(c).strip().lower() for c in new.columns}  # a text column the new file lacks is left out, not an error
    texts = history[[c for c in text_candidates(history, dropped) if c.strip().lower() in in_new]]
    encoder = TextEncoder()
    X_hist = np.hstack([feats.to_numpy(dtype=float), encoder.fit_transform(texts, y, seed)])
    features = list(feats.columns) + encoder.columns
    if not features:
        raise PilotError(NO_FEATURES)
    matched = _match_columns(new, features)
    X_new, blanks = _to_numbers(matched[list(feats.columns)])
    notes += encoder.notes()
    if blanks:
        notes.append(f"{blanks:,} blank or non-numeric cells in the new transactions were filled with the "
                     "history's typical value.")
    X_tr, X_te = impute_and_scale(X_hist, np.hstack([X_new, encoder.transform(matched)]))
    s = PreparedSplit(X_tr, y, X_te, np.zeros(len(new), dtype=int), features, dropped, "", len(history))
    quantum = qnn_scores(s, epochs=epochs, seed=seed, ensemble=ensemble, progress=progress)
    if progress:
        progress(ensemble / (ensemble + 1), "Training gradient boosting")
    boosting = classical_models(seed)[BOOSTING_NAME].fit(X_tr, y).predict_proba(X_te)[:, 1]

    order = np.argsort(-combine_scores(quantum, boosting), kind="stable")
    table = new.reset_index(drop=True).drop(columns=[c for c in RANK_COLUMNS if c in new.columns]).iloc[order]
    for i, (name, values) in enumerate(zip(RANK_COLUMNS, (np.arange(1, len(new) + 1), quantum[order].round(4),
                                                           boosting[order].round(4)), strict=True)):
        table.insert(i, name, values)
    return Ranking(table, len(y), int(y.sum()), features, notes)
