"""Batch scoring for the QuantumWallop product surface (REST API and CSV upload).

Turns raw transaction rows into fraud probabilities, a risk level and the features that
pushed each score most. Used by ``src/api.py`` and the app's batch-scoring tab, and kept
free of any web framework so it is unit-testable.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch

from .app_core import LoadedModel, default_feature_names

#: Probability thresholds for the risk levels shown in the chat and returned by the API.
HIGH, ELEVATED = 0.7, 0.4
#: Upper bound on rows per request, to keep a free-tier CPU host responsive.
MAX_ROWS = 5000
LABEL_COLUMNS = {"class", "label", "is_fraud", "fraud", "target", "y"}


def risk_level(p: float) -> str:
    """``high`` / ``elevated`` / ``low`` for a fraud probability."""
    return "high" if p >= HIGH else "elevated" if p >= ELEVATED else "low"


def raw_feature_names(lm: LoadedModel) -> list[str]:
    """Names of the raw input columns a caller sends (before scaling / PCA)."""
    if len(lm.raw_feature_names) == lm.n_raw:
        return list(lm.raw_feature_names)
    if "pca_components" not in lm.prep and len(lm.feature_names) == lm.n_raw:
        return list(lm.feature_names)
    return default_feature_names(lm.n_raw)


def to_model_inputs(lm: LoadedModel, rows: np.ndarray) -> torch.Tensor:
    """Raw rows ``(n, n_raw)`` -> model inputs: standard scaling, then PCA if the model used it."""
    x = torch.as_tensor(np.asarray(rows, dtype=np.float32))
    if x.ndim != 2 or x.shape[1] != lm.n_raw:
        raise ValueError(f"expected rows of {lm.n_raw} values, got shape {tuple(x.shape)}")
    if "scaler_mean" in lm.prep:
        x = (x - lm.prep["scaler_mean"]) / lm.prep["scaler_scale"]
    if "pca_components" in lm.prep:
        x = (x - lm.prep["pca_mean"]) @ lm.prep["pca_components"].T
    return x


def score_inputs(lm: LoadedModel, x: torch.Tensor, top: int = 3) -> list[dict[str, Any]]:
    """Score preprocessed inputs ``(n, n_inputs)``; each result carries its top drivers."""
    x = x.detach().clone().requires_grad_(True)
    logits = lm.model(x).reshape(-1)
    (grad,) = torch.autograd.grad(logits.sum(), x)  # rows are independent, so this is per-row
    contrib = (grad * x).detach()
    probs = torch.sigmoid(logits).detach()
    names = lm.feature_names or default_feature_names(x.shape[1])
    order = torch.argsort(contrib.abs(), dim=1, descending=True)[:, :top]
    results = []
    for r in range(x.shape[0]):
        p = float(probs[r])
        drivers = [{"feature": names[i] if i < len(names) else f"x{i + 1}",
                    "value": round(float(x[r, i].detach()), 4),
                    "effect": "raises risk" if contrib[r, i] > 0 else "lowers risk",
                    "contribution": round(float(contrib[r, i]), 4)} for i in order[r].tolist()]
        results.append({"fraud_probability": round(p, 6), "risk": risk_level(p), "drivers": drivers})
    return results


def score_rows(lm: LoadedModel, rows: Sequence[Sequence[float]] | np.ndarray, top: int = 3) -> list[dict[str, Any]]:
    """Score raw transaction rows. Raises ``ValueError`` on a wrong shape or too many rows."""
    rows = np.asarray(rows, dtype=np.float32)
    if rows.ndim == 1:
        rows = rows[None, :]
    if len(rows) > MAX_ROWS:
        raise ValueError(f"at most {MAX_ROWS} rows per request, got {len(rows)}")
    if not np.isfinite(rows).all():
        raise ValueError("rows contain missing or non-numeric values")
    return score_inputs(lm, to_model_inputs(lm, rows), top)


def rows_from_records(lm: LoadedModel, records: Sequence[dict[str, float]]) -> np.ndarray:
    """``[{feature: value}, ...]`` -> raw rows in the model's column order."""
    names = raw_feature_names(lm)
    missing = sorted({n for rec in records for n in names if n not in rec})
    if missing:
        raise ValueError(f"missing features: {', '.join(missing[:10])}" + (" ..." if len(missing) > 10 else ""))
    return np.array([[float(rec[n]) for n in names] for rec in records], dtype=np.float32)


def score_frame(lm: LoadedModel, df: pd.DataFrame) -> pd.DataFrame:
    """Score a table of transactions (e.g. an uploaded CSV) and append result columns.

    Uses the model's named columns when all are present (case and spaces ignored); otherwise the
    numeric columns, minus an obvious label column and row-ID columns, if their count matches the
    model. Rows with missing or non-numeric values are kept but not scored (risk "not scored").
    """
    names = raw_feature_names(lm)
    by_key = {str(c).strip().lower(): c for c in df.columns}
    if all(n.strip().lower() in by_key for n in names):
        cols = [by_key[n.strip().lower()] for n in names]
    else:
        from .pilot import _is_identifier

        cols = [c for c in df.select_dtypes(include=[np.number]).columns
                if str(c).strip().lower() not in LABEL_COLUMNS and not _is_identifier(str(c), df[c])]
        if len(cols) != lm.n_raw:
            raise ValueError(f"this model needs {lm.n_raw} numeric feature columns "
                             f"({', '.join(names[:4])}, ...); the file has {len(cols)}")
    rows = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    ok = np.isfinite(rows).all(axis=1) & (np.abs(rows) < 1e30).all(axis=1)
    if not ok.any():
        raise ValueError("no row has a complete set of numeric values")
    results = score_rows(lm, rows[ok])
    out = df.copy()
    prob = np.full(len(df), np.nan)
    prob[ok] = [r["fraud_probability"] for r in results]
    risk = np.array(["not scored (missing values)"] * len(df), dtype=object)
    risk[ok] = [r["risk"] for r in results]
    drivers = np.array([""] * len(df), dtype=object)
    drivers[ok] = ["; ".join(f"{d['feature']} ({d['effect']})" for d in r["drivers"]) for r in results]
    out["fraud_probability"], out["risk"], out["top_drivers"] = prob, risk, drivers
    return out
