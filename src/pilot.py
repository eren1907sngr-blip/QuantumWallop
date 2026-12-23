"""Pilot report: how QuantumWallop would have done on a prospect's own labelled history.

The published models expect fixed input columns (credit-card PCA features, Elliptic features), so they
cannot score another company's data directly. A pilot instead trains a small hybrid QNN on the
prospect's own past transactions and tests it on later ones, next to classical models on exactly the
same split. The output answers the fraud team's question: "if we had reviewed the riskiest 1%, how many
of our known fraud cases would we have caught, and how many alerts would have been real?"

    from src.pilot import run_pilot, report_markdown
    result = run_pilot(df, label_column="is_fraud", time_column="timestamp")
    print(report_markdown(result))

Research demo, not financial advice. Everything runs in memory; nothing is stored.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

from .metrics import rate_label
from .model import HybridQNN, ModelConfig

#: Column names tried, in order, when the caller does not name the label column.
LABEL_CANDIDATES = ("is_fraud", "isfraud", "fraud", "class", "label", "target", "y", "illicit")
#: Column names tried when the caller does not name a time column.
TIME_CANDIDATES = ("timestamp", "time", "date", "datetime", "created_at", "time_step", "step")
MAX_PILOT_ROWS = 50_000
MIN_FRAUD_PER_SPLIT = 5
PILOT_RATES = (0.01, 0.05)
_TRUE = {"1", "true", "yes", "y", "fraud", "illicit", "t"}
_FALSE = {"0", "false", "no", "n", "legit", "licit", "normal", "f"}


class PilotError(ValueError):
    """The uploaded data cannot be used for a pilot; the message says why and what to fix."""


@dataclass
class PilotResult:
    """Everything a pilot report shows."""

    n_rows: int
    n_train: int
    n_test: int
    fraud_test: int
    features: list[str]
    dropped_columns: list[str]
    split: str
    models: dict[str, dict[str, Any]] = field(default_factory=dict)
    seconds: float = 0.0


def _find_column(columns: list[str], wanted: str | None, candidates: tuple[str, ...]) -> str | None:
    if wanted:
        for c in columns:
            if c == wanted or c.lower() == wanted.strip().lower():
                return c
        raise PilotError(f"Column '{wanted}' not found. Columns: {', '.join(columns[:20])}")
    lower = {c.lower(): c for c in columns}
    return next((lower[c] for c in candidates if c in lower), None)


def _to_binary(s: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
        vals = pd.to_numeric(s, errors="coerce")
        if vals.isna().any() or not set(np.unique(vals)).issubset({0, 1}):
            raise PilotError("The label column must contain only 0/1 (or yes/no, true/false, fraud/legit).")
        return vals.astype(int).to_numpy()
    norm = s.astype(str).str.strip().str.lower()
    unknown = sorted(set(norm) - _TRUE - _FALSE)
    if unknown:
        raise PilotError(f"Unrecognised label values: {', '.join(unknown[:5])}. Use 0/1 or fraud/legit.")
    return norm.isin(_TRUE).astype(int).to_numpy()


def _sort_key(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s
    parsed = pd.to_datetime(s, errors="coerce", utc=True)
    if parsed.isna().mean() > 0.5:
        raise PilotError(f"Time column '{s.name}' is neither numeric nor a date.")
    return parsed


def alert_stats(y: np.ndarray, scores: np.ndarray, rate: float) -> dict[str, float]:
    """Recall and precision when reviewing the top ``rate`` share of rows by score."""
    k = max(1, int(round(rate * len(y))))
    top = y[np.argsort(-scores, kind="stable")[:k]]
    total = int(y.sum())
    return {"alerts": k, "caught": int(top.sum()),
            "recall": float(top.sum() / total) if total else float("nan"),
            "precision": float(top.mean())}


def _evaluate(y: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {"pr_auc": float(average_precision_score(y, scores)),
                           "roc_auc": float(roc_auc_score(y, scores))}
    for rate in PILOT_RATES:
        out[rate_label(rate)] = alert_stats(y, scores, rate)
    return out


def _train_qnn(X: np.ndarray, y: np.ndarray, n_qubits: int, n_layers: int, epochs: int,
               seed: int, reupload: bool = False) -> HybridQNN:
    torch.manual_seed(seed)
    model = HybridQNN(ModelConfig(in_features=X.shape[1], n_qubits=n_qubits, n_layers=n_layers,
                                  reupload=reupload))
    pos = max(1, int(y.sum()))
    pos_weight = ((len(y) - pos) / pos) ** 0.5  # sqrt balancing: what worked best on the public data
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(yt), generator=gen).split(256):
            opt.zero_grad()
            loss_fn(model(Xt[idx]), yt[idx]).backward()
            opt.step()
    model.eval()
    return model


@dataclass
class PreparedSplit:
    """Scaled train/test arrays plus what the report needs to describe them."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    features: list[str]
    dropped_columns: list[str]
    split: str
    n_rows: int


def prepare_split(df: pd.DataFrame, label_column: str | None = None, time_column: str | None = None,
                  test_share: float = 0.3, seed: int = 42, max_rows: int | None = MAX_PILOT_ROWS) -> PreparedSplit:
    """Find label/time columns, split by time (or stratified), impute medians and scale on train only."""
    if max_rows and len(df) > max_rows:
        raise PilotError(f"Please upload at most {max_rows:,} rows.")
    cols = [str(c) for c in df.columns]
    df = df.set_axis(cols, axis=1)
    label = _find_column(cols, label_column, LABEL_CANDIDATES)
    if label is None:
        raise PilotError("No label column found. Name it is_fraud / fraud / label, or type its name.")
    tcol = _find_column([c for c in cols if c != label], time_column, TIME_CANDIDATES)
    y_all = _to_binary(df[label])

    feature_df = df.drop(columns=[label] + ([tcol] if tcol else []))
    numeric = [c for c in feature_df.columns if pd.api.types.is_numeric_dtype(feature_df[c])]
    dropped = [c for c in feature_df.columns if c not in numeric]
    numeric = [c for c in numeric if feature_df[c].nunique(dropna=True) > 1]
    if not numeric:
        raise PilotError("No numeric feature columns found (amounts, counts, scores...).")
    X_all = feature_df[numeric].to_numpy(dtype=float)

    if tcol:
        order = np.argsort(_sort_key(df[tcol]).to_numpy(), kind="stable")
        cut = int(round(len(order) * (1 - test_share)))
        tr, te = order[:cut], order[cut:]
        split = f"by time ('{tcol}'): train on the earliest {1 - test_share:.0%}, test on the latest {test_share:.0%}"
    else:
        if y_all.sum() < 2 * MIN_FRAUD_PER_SPLIT:
            raise PilotError(f"Need at least {2 * MIN_FRAUD_PER_SPLIT} fraud cases; found {int(y_all.sum())}.")
        tr, te = train_test_split(np.arange(len(y_all)), test_size=test_share, stratify=y_all, random_state=seed)
        split = f"random, stratified ({1 - test_share:.0%} train / {test_share:.0%} test); add a time column for a stricter test"
    y_tr, y_te = y_all[tr], y_all[te]
    if y_tr.sum() < MIN_FRAUD_PER_SPLIT or y_te.sum() < MIN_FRAUD_PER_SPLIT:
        raise PilotError(f"Need at least {MIN_FRAUD_PER_SPLIT} fraud cases in both the earlier and later part "
                         f"(found {int(y_tr.sum())} and {int(y_te.sum())}).")

    X_tr, X_te = X_all[tr], X_all[te]
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X_tr = np.where(np.isnan(X_tr), med, X_tr)
    X_te = np.where(np.isnan(X_te), med, X_te)
    scaler = StandardScaler().fit(X_tr)
    return PreparedSplit(scaler.transform(X_tr), y_tr, np.clip(scaler.transform(X_te), -10, 10), y_te,
                         numeric, dropped, split, len(df))


def qnn_scores(s: PreparedSplit, n_qubits: int = 4, n_layers: int = 2, epochs: int = 4,
               max_train_rows: int = 15_000, seed: int = 42, reupload: bool = True,
               ensemble: int = 5) -> np.ndarray:
    """Test-set fraud probabilities from an ensemble of independently trained QNNs.

    Members differ in initialisation, shuffling and negative subsample; their probabilities are
    averaged. Single QNN runs vary a lot; the average is stable.
    """
    q = np.zeros(len(s.y_test))
    members = max(1, int(ensemble))
    X_te = torch.tensor(s.X_test, dtype=torch.float32)
    for i in range(members):
        rng = np.random.default_rng(seed + i)
        idx = np.arange(len(s.y_train))
        if len(idx) > max_train_rows:  # keep every fraud case, subsample the rest (speed on free CPUs)
            pos = idx[s.y_train == 1]
            neg = rng.choice(idx[s.y_train == 0], size=max(max_train_rows - len(pos), 1), replace=False)
            idx = np.concatenate([pos, neg])
        qnn = _train_qnn(s.X_train[idx], s.y_train[idx], n_qubits, n_layers, epochs, seed + i, reupload)
        with torch.no_grad():
            q += qnn.predict_proba(X_te).numpy().ravel() / members
    return q


def qnn_name(n_qubits: int = 4, ensemble: int = 5) -> str:
    """Display name of the pilot QNN."""
    return f"QuantumWallop QNN ({n_qubits} qubits" + (f", ensemble of {ensemble}" if ensemble > 1 else "") + ", quantum)"


def run_pilot(df: pd.DataFrame, label_column: str | None = None, time_column: str | None = None,
              test_share: float = 0.3, n_qubits: int = 4, n_layers: int = 2, epochs: int = 4,
              max_train_rows: int = 15_000, seed: int = 42, reupload: bool = True,
              ensemble: int = 5) -> PilotResult:
    """Train on the earlier part of ``df``, test on the later part, compare QNN with classical models.

    With a time column the split is by time (no peeking into the future); without one it is a
    stratified random split. Non-numeric columns other than the label are ignored. The QNN uses
    data re-uploading by default: on Elliptic it beat the plain circuit (PR-AUC 0.63 vs 0.52 here).
    ``ensemble`` QNNs are trained and averaged (default 5): chosen on a validation period of Elliptic,
    where the average lifted PR-AUC from 0.68 (single QNN) to 0.92.
    """
    t0 = time.time()
    s = prepare_split(df, label_column, time_column, test_share, seed)
    result = PilotResult(n_rows=s.n_rows, n_train=len(s.y_train), n_test=len(s.y_test),
                         fraud_test=int(s.y_test.sum()), features=s.features,
                         dropped_columns=s.dropped_columns, split=s.split)
    q = qnn_scores(s, n_qubits, n_layers, epochs, max_train_rows, seed, reupload, ensemble)
    result.models[qnn_name(n_qubits, max(1, int(ensemble)))] = _evaluate(s.y_test, q)
    for name, clf in classical_models(seed).items():
        clf.fit(s.X_train, s.y_train)
        result.models[name] = _evaluate(s.y_test, clf.predict_proba(s.X_test)[:, 1])
    result.seconds = round(time.time() - t0, 1)
    return result


def classical_models(seed: int = 42) -> dict[str, Any]:
    """The classical models every pilot is compared with."""
    return {
        "Gradient boosting (classical)": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.1, class_weight="balanced", random_state=seed),
        "Logistic regression (classical)": LogisticRegression(class_weight="balanced", max_iter=2000),
    }


def report_markdown(r: PilotResult) -> str:
    """A one-page pilot report a fraud team can read and forward."""
    k1 = next(iter(r.models.values()))["1%"]["alerts"]
    lines = [
        "# QuantumWallop pilot report",
        "",
        f"Tested on **{r.n_test:,}** later transactions with **{r.fraud_test}** known fraud cases "
        f"({r.fraud_test / r.n_test:.2%}). Models were trained on {r.n_train:,} earlier transactions "
        f"using {len(r.features)} numeric columns. Split: {r.split}.",
        "",
        f"**If your team had reviewed the riskiest 1% ({k1:,} transactions):**",
        "",
        "| Model | Known fraud caught (top 1%) | Alerts that were fraud | Caught in top 5% | PR-AUC |",
        "|---|---|---|---|---|",
    ]
    for name, m in r.models.items():
        a1, a5 = m["1%"], m["5%"]
        lines.append(f"| {name} | {a1['caught']} of {r.fraud_test} ({a1['recall']:.1%}) | {a1['precision']:.0%} "
                     f"| {a5['recall']:.1%} | {m['pr_auc']:.3f} |")
    best_possible = min(1.0, k1 / r.fraud_test)
    lines += [
        "",
        f"The most any model can catch in the top 1% is {best_possible:.1%} "
        f"({min(k1, r.fraud_test)} of {r.fraud_test}).",
        "PR-AUC summarises ranking quality over all thresholds (1.0 = perfect; random = the fraud rate).",
    ]
    if r.dropped_columns:
        lines += ["", f"Ignored non-numeric columns: {', '.join(r.dropped_columns[:10])}"
                  + (" ..." if len(r.dropped_columns) > 10 else "") + ". Encode them as numbers to use them."]
    lines += ["", f"Run time {r.seconds:.0f} s on CPU simulation. Research demo, not financial advice; "
              "results on a small upload are noisy. Contact: https://github.com/eren1907sngr-blip/QuantumWallop"]
    return "\n".join(lines)


def sample_pilot_frame(n_rows: int = 6000, seed: int = 7) -> pd.DataFrame:
    """Synthetic labelled history with a timestamp, for trying the pilot without real data."""
    from .data import _load_synthetic

    X, y = _load_synthetic(n_samples=n_rows, n_features=12, seed=seed)
    df = X.rename(columns=lambda c: f"feature_{c[1:]}")
    df.insert(0, "transaction_id", [f"tx{i:06d}" for i in range(n_rows)])
    df.insert(1, "timestamp", pd.date_range("2026-01-01", periods=n_rows, freq="7min").astype(str))
    df["is_fraud"] = y.to_numpy()
    return df
