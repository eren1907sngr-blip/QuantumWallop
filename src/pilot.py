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

import re
import time
from dataclasses import dataclass, field
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

from .adam import Adam
from .customer_history import CustomerColumns, history_features, hour_features, seconds
from .metrics import rate_label
from .model import HybridQNN, ModelConfig
from .text_columns import TextEncoder

#: Column names tried, in order, when the caller does not name the label column.
LABEL_CANDIDATES = ("is_fraud", "isfraud", "fraud", "class", "label", "target", "y", "illicit")
#: Column names tried when the caller does not name a time column.
TIME_CANDIDATES = ("timestamp", "time", "date", "datetime", "created_at", "time_step", "step")
#: Column names tried when the caller does not name the transaction amount column.
AMOUNT_CANDIDATES = ("amount", "transaction_amount", "transactionamt", "amt", "amount_usd", "usd_amount", "total_amount")
BOOSTING_NAME = "Gradient boosting (classical)"
FOREST_NAME = "Random forest (classical)"
#: The QNN ensemble, gradient boosting and the random forest used together (see ``combine_scores``).
COMBINED_NAME = "Combined (quantum + boosting + forest)"
MAX_PILOT_ROWS = 50_000
NO_FEATURES = ("No usable columns found. Add numbers (amounts, counts, scores...) or text whose values repeat "
               "(transaction type, country, card type...).")
MIN_FRAUD_PER_SPLIT = 5
PILOT_RATES = (0.01, 0.05)
#: Review shares plotted in the report's "fraud caught" chart.
CURVE_RATES = (0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20)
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
    curves: dict[str, list[float]] = field(default_factory=dict)  # recall at each CURVE_RATES share
    amount_column: str | None = None
    fraud_value: float = 0.0  # total amount of the known fraud in the test part; 0 = no amounts to report
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)


def find_column(columns: list[str], wanted: str | None, candidates: tuple[str, ...]) -> str | None:
    if wanted:
        for c in columns:
            if c == wanted or c.strip().lower() == wanted.strip().lower():
                return c
        raise PilotError(f"Column '{wanted}' not found. Columns: {', '.join(columns[:20])}")
    lower = {c.strip().lower(): c for c in columns}
    return next((lower[c] for c in candidates if c in lower), None)


_ID_NAME = re.compile(r"^(unnamed:\s*\d+|index|row|id|.*[_ ]id|.*id_?)$", re.IGNORECASE)


def _is_identifier(name: str, s: pd.Series) -> bool:
    """Row ids / exported index columns: they encode row order, not behaviour, and would leak time."""
    return bool(_ID_NAME.match(name.strip())) and s.nunique(dropna=True) > 0.9 * len(s)


def coerce_numeric(s: pd.Series, min_share: float = 0.95) -> pd.Series | None:
    """Numbers stored as text ("1,250.00", "$30", a stray "n/a"): convert if at least ``min_share`` parse."""
    if pd.api.types.is_bool_dtype(s):
        return s.astype(float)
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    text = s.astype(str).str.strip().str.replace(r"[$€£₺,\s]", "", regex=True)
    nums = pd.to_numeric(text.where(s.notna()), errors="coerce")
    return nums if nums.notna().sum() >= min_share * s.notna().sum() and s.notna().any() else None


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


def value_caught(y: np.ndarray, scores: np.ndarray, amounts: np.ndarray, rate: float) -> float:
    """Total amount of the known fraud inside the riskiest ``rate`` share of rows."""
    k = max(1, int(round(rate * len(y))))
    top = np.argsort(-scores, kind="stable")[:k]
    return float((amounts[top] * y[top]).sum())


def _catch_curve(y: np.ndarray, scores: np.ndarray) -> list[float]:
    """Share of known fraud caught at each review share in ``CURVE_RATES``."""
    return [alert_stats(y, scores, rate)["recall"] for rate in CURVE_RATES]


def _train_qnn(X: np.ndarray, y: np.ndarray, n_qubits: int, n_layers: int, epochs: int,
               seed: int, reupload: bool = False) -> HybridQNN:
    torch.manual_seed(seed)
    model = HybridQNN(ModelConfig(in_features=X.shape[1], n_qubits=n_qubits, n_layers=n_layers,
                                  reupload=reupload))
    pos = max(1, int(y.sum()))
    pos_weight = ((len(y) - pos) / pos) ** 0.5  # sqrt balancing: what worked best on the public data
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32))
    opt = Adam(model.parameters(), lr=0.01)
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
    notes: list[str] = field(default_factory=list)
    amount_column: str | None = None
    amount_test: np.ndarray | None = None  # unscaled amounts of the test rows


def labelled_rows(df: pd.DataFrame, label: str) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Rows that have a label, their 0/1 labels, and notes on anything the reader should know."""
    missing = df[label].isna() | (df[label].astype(str).str.strip() == "")
    df = df.loc[~missing].reset_index(drop=True)
    y = _to_binary(df[label])
    notes = [f"Skipped {int(missing.sum()):,} rows with no label."] if missing.any() else []
    if len(y) and y.mean() > 0.5:
        notes.append(f"{y.mean():.0%} of rows are labelled fraud. Check that 1 means fraud.")
    return df, y, notes


def numeric_features(df: pd.DataFrame, not_numbers: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Usable numeric columns, and the names of the text, row-id and ``not_numbers`` columns left out."""
    numeric: dict[str, pd.Series] = {}
    dropped: list[str] = []
    for c in df.columns:
        col = coerce_numeric(df[c])
        if col is None or c in (not_numbers or []) or _is_identifier(c, df[c]):
            dropped.append(c)
            continue
        col = col.replace([np.inf, -np.inf], np.nan).clip(-1e12, 1e12)
        if col.nunique(dropna=True) > 1:
            numeric[c] = col
    return pd.DataFrame(numeric, index=df.index), dropped


def text_candidates(df: pd.DataFrame, not_numeric: list[str]) -> list[str]:
    """Text columns a ``TextEncoder`` may choose from: everything not numeric except row ids."""
    return [c for c in not_numeric if not _is_identifier(c, df[c])]


def impute_and_scale(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fill blanks with training medians and standard-scale, both learned on the training rows only."""
    med = np.nanmedian(X_train, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X_train, X_test = (np.where(np.isnan(x), med, x) for x in (X_train, X_test))
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), np.clip(scaler.transform(X_test), -10, 10)


def prepare_split(df: pd.DataFrame, label_column: str | None = None, time_column: str | None = None,
                  test_share: float = 0.3, seed: int = 42, max_rows: int | None = MAX_PILOT_ROWS,
                  amount_column: str | None = None) -> PreparedSplit:
    """Find label/time columns, split by time (or stratified), impute medians and scale on train only."""
    if max_rows and len(df) > max_rows:
        raise PilotError(f"Please upload at most {max_rows:,} rows.")
    cols = [str(c) for c in df.columns]
    df = df.set_axis(cols, axis=1)
    label = find_column(cols, label_column, LABEL_CANDIDATES)
    if label is None:
        raise PilotError("No label column found. Name it is_fraud / fraud / label, or type its name.")
    tcol = find_column([c for c in cols if c != label], time_column, TIME_CANDIDATES)
    acol = find_column([c for c in cols if c not in (label, tcol)], amount_column, AMOUNT_CANDIDATES)
    auto_time_note = None
    if tcol and not time_column:  # auto-detected: fall back to a random split if it isn't a time
        try:
            _sort_key(df[tcol])
        except PilotError:
            auto_time_note = f"Column '{tcol}' isn't a date or number, so the split is random."
            tcol = None
    df, y_all, label_notes = labelled_rows(df, label)
    columns = CustomerColumns(df.drop(columns=[c for c in (label, tcol, acol) if c]))
    feats, dropped = numeric_features(df.drop(columns=[label] + ([tcol] if tcol else [])), columns.not_numbers())
    notes = ([auto_time_note] if auto_time_note else []) + label_notes

    amounts = None
    if acol:
        parsed = coerce_numeric(df[acol])
        if parsed is not None:  # refunds and blanks count as nothing lost
            amounts = parsed.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0, 1e12).to_numpy()
        elif amount_column:
            raise PilotError(f"Amount column '{acol}' is not numeric.")
    own = feats.shape[1]
    times = seconds(df[tcol]) if tcol else None
    if times is not None:  # compare each row with the same customer's earlier rows
        feats = pd.concat([feats, hour_features(df[tcol]), history_features(df[columns.groups], times, amounts)], axis=1)
    numeric, X_all = list(feats.columns), feats.to_numpy(dtype=float)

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

    texts, encoder = df[[c for c in text_candidates(df, dropped) if c not in columns.not_text()]], TextEncoder()
    X_tr = np.hstack([X_all[tr], encoder.fit_transform(texts.iloc[tr], y_tr, seed)])
    if not own and not encoder.columns:
        raise PilotError(NO_FEATURES)
    X_tr, X_te = impute_and_scale(X_tr, np.hstack([X_all[te], encoder.transform(texts.iloc[te])]))
    used = encoder.columns + (columns.groups if times is not None else [])
    dropped = [c for c in dropped if c not in used]
    notes += encoder.notes() + columns.notes(compared=times is not None)
    return PreparedSplit(X_tr, y_tr, X_te, y_te,
                         numeric + encoder.columns, dropped, split, len(df), notes, acol if amounts is not None else None,
                         amounts[te] if amounts is not None else None)


def qnn_scores(s: PreparedSplit, n_qubits: int = 4, n_layers: int = 2, epochs: int = 4,
               max_train_rows: int = 15_000, seed: int = 42, reupload: bool = True,
               ensemble: int = 5, progress: Callable[[float, str], None] | None = None) -> np.ndarray:
    """Test-set fraud probabilities from an ensemble of independently trained QNNs.

    Members differ in initialisation, shuffling and negative subsample; their probabilities are
    averaged. Single QNN runs vary a lot; the average is stable.
    """
    q = np.zeros(len(s.y_test))
    members = max(1, int(ensemble))
    X_te = torch.tensor(s.X_test, dtype=torch.float32)
    for i in range(members):
        if progress:
            progress(i / (members + 1), f"Training quantum model {i + 1} of {members}")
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


def combine_scores(*scores: np.ndarray) -> np.ndarray:
    """Merge several models' review lists into one ranking (higher = review first).

    Uses the geometric mean of each row's position in every list, so a row near the top of either list
    stays near the top. Only the order is meaningful: the result is not a probability.
    """
    n = len(scores[0])
    return -sum(np.log((n + 1 - rankdata(s)) / n) for s in scores) / len(scores)


def qnn_name(n_qubits: int = 4, ensemble: int = 5) -> str:
    """Display name of the pilot QNN."""
    return f"QuantumWallop QNN ({n_qubits} qubits" + (f", ensemble of {ensemble}" if ensemble > 1 else "") + ", quantum)"


def run_pilot(df: pd.DataFrame, label_column: str | None = None, time_column: str | None = None,
              test_share: float = 0.3, n_qubits: int = 4, n_layers: int = 2, epochs: int = 4,
              max_train_rows: int = 15_000, seed: int = 42, reupload: bool = True,
              ensemble: int = 5, progress: Callable[[float, str], None] | None = None,
              amount_column: str | None = None) -> PilotResult:
    """Train on the earlier part of ``df``, test on the later part, compare QNN with classical models.

    With a time column the split is by time (no peeking into the future); without one it is a
    stratified random split. Text columns whose values repeat and relate to fraud
    are used too (``text_columns``). The QNN uses
    data re-uploading by default: on Elliptic it beat the plain circuit (PR-AUC 0.63 vs 0.52 here).
    ``ensemble`` QNNs are trained and averaged (default 5): chosen on a validation period of Elliptic,
    where the average lifted PR-AUC from 0.68 (single QNN) to 0.92.
    The report also shows both models as one list: ``combine_scores`` of the QNN, gradient boosting and a random forest.
    With an amount column (named, or found as "amount", "amt"...) the report also adds up the money.
    """
    t0 = time.time()
    s = prepare_split(df, label_column, time_column, test_share, seed, amount_column=amount_column)
    scores = {qnn_name(n_qubits, max(1, int(ensemble))):
              qnn_scores(s, n_qubits, n_layers, epochs, max_train_rows, seed, reupload, ensemble, progress)}
    if progress:
        progress(ensemble / (ensemble + 1), "Training classical models")
    for name, clf in classical_models(seed).items():
        scores[name] = clf.fit(s.X_train, s.y_train).predict_proba(s.X_test)[:, 1]
    return build_result(s, scores, seconds=time.time() - t0)


def build_result(s: PreparedSplit, scores: dict[str, np.ndarray], seconds: float = 0.0) -> PilotResult:
    """Evaluate test scores (quantum model first, then the classical ones) and add the combined list."""
    result = PilotResult(n_rows=s.n_rows, n_train=len(s.y_train), n_test=len(s.y_test),
                         fraud_test=int(s.y_test.sum()), features=s.features, seconds=round(seconds, 1),
                         dropped_columns=s.dropped_columns, split=s.split, notes=list(s.notes))
    if s.amount_test is not None:
        result.amount_column, result.fraud_value = s.amount_column, float((s.amount_test * s.y_test).sum())
    combined = combine_scores(next(iter(scores.values())), scores[BOOSTING_NAME], scores[FOREST_NAME])
    for name, p in {**scores, COMBINED_NAME: combined}.items():
        result.models[name] = _evaluate(s.y_test, p)
        result.curves[name] = _catch_curve(s.y_test, p)
        if s.amount_test is not None:
            for rate in PILOT_RATES:
                result.models[name][rate_label(rate)]["value"] = value_caught(s.y_test, p, s.amount_test, rate)
    return result


def classical_models(seed: int = 42) -> dict[str, Any]:
    """The classical models every pilot is compared with."""
    return {
        BOOSTING_NAME: HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=5.0,
            random_state=seed),
        FOREST_NAME: RandomForestClassifier(
            80, min_samples_leaf=2, max_samples=0.5, class_weight="balanced_subsample", random_state=seed),
        "Logistic regression (classical)": LogisticRegression(class_weight="balanced", max_iter=2000),
    }


def combined_sentence(r: PilotResult) -> str:
    """What the quantum model, gradient boosting and the random forest catch as one review list."""
    m = r.models[COMBINED_NAME]["1%"]
    amount = f", {m['value'] / r.fraud_value:.0%} of the fraud amount" if r.fraud_value > 0 else ""
    return (f"One review list built from the quantum model, gradient boosting and a random forest would have caught "
            f"{m['caught']} of {r.fraud_test:,}{amount}.")


def value_sentence(r: PilotResult) -> str | None:
    """The money behind the quantum model's top-1% catch, or None when the data has no amounts."""
    if r.fraud_value <= 0:
        return None
    caught, *others = [m["1%"]["value"] for name, m in r.models.items() if name != COMBINED_NAME]
    return (f"By amount ('{r.amount_column}'), those cases add up to {caught:,.0f} of {r.fraud_value:,.0f} "
            f"in known fraud ({caught / r.fraud_value:.0%}); best classical model: {max(others) / r.fraud_value:.0%}.")


def report_markdown(r: PilotResult) -> str:
    """A one-page pilot report a fraud team can read and forward."""
    k1 = next(iter(r.models.values()))["1%"]["alerts"]
    lines = [
        "# QuantumWallop pilot report",
        "",
        f"Tested on **{r.n_test:,}** later transactions with **{r.fraud_test}** known fraud cases "
        f"({r.fraud_test / r.n_test:.2%}). Models were trained on {r.n_train:,} earlier transactions "
        f"using {len(r.features)} columns. Split: {r.split}.",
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
    if value := value_sentence(r):
        lines += ["", f"{value} Share of the fraud amount caught in the top 1%: "
                  + ", ".join(f"{n} {m['1%']['value'] / r.fraud_value:.0%}" for n, m in r.models.items()) + "."]
    lines += ["", combined_sentence(r)]
    best_possible = min(1.0, k1 / r.fraud_test)
    lines += [
        "",
        f"The most any model can catch in the top 1% is {best_possible:.1%} "
        f"({min(k1, r.fraud_test)} of {r.fraud_test}).",
        "PR-AUC summarises ranking quality over all thresholds (1.0 = perfect; random = the fraud rate).",
    ]
    if r.dropped_columns:
        lines += ["", f"Columns not used (IDs, customer details, or text with no usable link to fraud): {', '.join(r.dropped_columns[:10])}"
                  + (" ..." if len(r.dropped_columns) > 10 else "") + "."]
    for note in r.notes:
        lines += ["", f"Note: {note}"]
    lines += ["", f"Run time {r.seconds:.0f} s on CPU simulation. Research demo, not financial advice; "
              "results on a small upload are noisy. Contact: https://github.com/eren1907sngr-blip/QuantumWallop"]
    return "\n".join(lines)


def sample_pilot_frame(n_rows: int = 6000, seed: int = 7, amounts: bool = False) -> pd.DataFrame:
    """Synthetic labelled history with a timestamp, for trying the pilot without real data.

    ``amounts`` adds random amounts unrelated to fraud (off by default: the leaderboard uses this frame).
    """
    from .data import _load_synthetic

    X, y = _load_synthetic(n_samples=n_rows, n_features=12, seed=seed)
    df = X.rename(columns=lambda c: f"feature_{c[1:]}")
    df.insert(0, "transaction_id", [f"tx{i:06d}" for i in range(n_rows)])
    df.insert(1, "timestamp", pd.date_range("2026-01-01", periods=n_rows, freq="7min").astype(str))
    if amounts:
        df["amount"] = np.random.default_rng(seed).lognormal(4.0, 1.0, n_rows).round(2)
    df["is_fraud"] = y.to_numpy()
    return df
