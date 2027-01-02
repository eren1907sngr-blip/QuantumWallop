"""Rank new transactions with models trained on your own labelled history.

The published models need fixed input columns, so they cannot score another company's export. Here the
QNN ensemble, gradient boosting and a random forest are trained on the caller's past transactions and then rank new,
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
    AMOUNT_CANDIDATES,
    BOOSTING_NAME,
    FOREST_NAME,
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
from .customer_history import CustomerColumns, group_keys, history_features, hour_features, seconds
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

RANK_COLUMNS = ("review_rank", "quantum_score", "boosting_score", "forest_score")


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


def _behaviour(history: pd.DataFrame, new: pd.DataFrame, groups: list[str], tcol: str | None,
               acol: str | None) -> tuple[pd.DataFrame | None, pd.DataFrame | None, str | None]:
    """Time-of-day and customer-history signals for both files; the new rows also look back into the history.

    Needs the time column in both files. Returns ``(past rows, new rows, note for the reader)``.
    """
    lower = {str(c).strip().lower(): c for c in new.columns}
    groups = [g for g in groups if g.strip().lower() in lower]
    if not tcol:
        return None, None, None
    if tcol.strip().lower() not in lower:
        return None, None, (f"Add the time column '{tcol}' to the new transactions too: they could not be compared "
                            "with each customer's earlier payments.") if groups else None
    new_time = new[lower[tcol.strip().lower()]]
    t_past, t_new = seconds(history[tcol]), seconds(new_time)
    if t_past is None or t_new is None or (pd.api.types.is_numeric_dtype(history[tcol])
                                           != pd.api.types.is_numeric_dtype(new_time)):
        return None, None, f"The time column '{tcol}' could not be read in every row, so it was not used."
    both = pd.DataFrame({g: pd.concat([group_keys(history[g]), group_keys(new[lower[g.strip().lower()]])],
                                      ignore_index=True) for g in groups}, index=range(len(history) + len(new)))
    amounts = None
    if acol and acol.strip().lower() in lower:
        parts = [coerce_numeric(s, min_share=0.0) for s in (history[acol], new[lower[acol.strip().lower()]])]
        if all(p is not None for p in parts):
            amounts = pd.concat(parts, ignore_index=True).clip(0, 1e12).to_numpy()
    signals = history_features(both, np.concatenate([t_past, t_new]), amounts)
    hours = hour_features(pd.concat([pd.Series(history[tcol]), pd.Series(new_time)], ignore_index=True))
    signals = pd.concat([hours, signals], axis=1)
    return (signals.iloc[:len(history)], signals.iloc[len(history):], None) if signals.shape[1] else (None, None, None)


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
    acol = find_column([c for c in cols if c not in (label, tcol)], None, AMOUNT_CANDIDATES)
    columns = CustomerColumns(history.drop(columns=[c for c in (label, tcol, acol) if c]))
    feats, dropped = numeric_features(history.drop(columns=[label] + ([tcol] if tcol else [])), columns.not_numbers())
    in_new = {str(c).strip().lower() for c in new.columns}  # a text column the new file lacks is left out, not an error
    texts = history[[c for c in text_candidates(history, dropped)
                     if c.strip().lower() in in_new and c not in columns.not_text()]]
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
    X_new = np.hstack([X_new, encoder.transform(matched)])
    past, now, note = _behaviour(history, new, columns.groups, tcol, acol)
    if past is not None and now is not None:
        X_hist, X_new = np.hstack([X_hist, past]), np.hstack([X_new, now])
        features += list(past.columns)
    notes += ([note] if note else []) + columns.notes(compared=past is not None)
    X_tr, X_te = impute_and_scale(X_hist, X_new)
    s = PreparedSplit(X_tr, y, X_te, np.zeros(len(new), dtype=int), features, dropped, "", len(history))
    quantum = qnn_scores(s, epochs=epochs, seed=seed, ensemble=ensemble, progress=progress)
    if progress:
        progress(ensemble / (ensemble + 1), "Training classical models")
    classical = classical_models(seed)
    boosting, forest = (classical[m].fit(X_tr, y).predict_proba(X_te)[:, 1] for m in (BOOSTING_NAME, FOREST_NAME))

    order = np.argsort(-combine_scores(quantum, boosting, forest), kind="stable")
    table = new.reset_index(drop=True).drop(columns=[c for c in RANK_COLUMNS if c in new.columns]).iloc[order]
    for i, (name, values) in enumerate(zip(RANK_COLUMNS, (np.arange(1, len(new) + 1), quantum[order].round(4),
                                                           boosting[order].round(4), forest[order].round(4)),
                                            strict=True)):
        table.insert(i, name, values)
    return Ranking(table, len(y), int(y.sum()), features, notes)
