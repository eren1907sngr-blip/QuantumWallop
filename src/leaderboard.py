"""Live leaderboard: every model on the same time split, re-run on a schedule.

A GitHub Actions workflow (``.github/workflows/leaderboard.yml``) runs this daily and on every
change to ``main``, then publishes ``leaderboard.json`` / ``LEADERBOARD.md`` / ``history.jsonl`` to
the ``leaderboard`` branch. The app's Leaderboard tab and ``GET /api/leaderboard`` read the latest
file from there, so the ranking updates itself without a redeploy::

    python -m src.leaderboard --datasets synthetic elliptic creditcard --out-dir leaderboard

Ranking: known fraud caught in the riskiest 1% of transactions (what a fraud team can review),
ties broken by PR-AUC. Research demo, not financial advice.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier

from .metrics import rate_label
from .pilot import (
    PILOT_RATES,
    PreparedSplit,
    _evaluate,
    balance_weight,
    classical_models,
    money_stats,
    prepare_split,
    qnn_name,
    qnn_odds_weight,
    qnn_scores,
    sample_pilot_frame,
)

DEFAULT_URL = ("https://raw.githubusercontent.com/eren1907sngr-blip/QuantumWallop/"
               "leaderboard/leaderboard.json")
DISCLAIMER = "Research demo, not financial advice."


def _load_synthetic() -> tuple[pd.DataFrame, str, str | None]:
    return sample_pilot_frame(n_rows=20_000), "is_fraud", "timestamp"


def _load_elliptic() -> tuple[pd.DataFrame, str, str | None]:
    from .data import _load_elliptic as load

    X, y = load()
    df = X.copy()
    df["illicit"] = y.to_numpy()
    return df, "illicit", "time_step"


def _load_creditcard() -> tuple[pd.DataFrame, str, str | None]:
    from .data import _load_openml

    X, y = _load_openml(1597, "Class")
    df = X.copy()
    df["Class"] = y.to_numpy()
    if "Time" in df.columns:
        return df, "Class", "Time"
    # The OpenML copy drops the Time column but keeps the original chronological row order
    # (two days of transactions), so row order is the time axis.
    df["row_order"] = np.arange(len(df))
    return df, "Class", "row_order"


#: name -> (description, loader returning (frame, label column, time column))
DATASETS: dict[str, tuple[str, Callable[[], tuple[pd.DataFrame, str, str | None]]]] = {
    "elliptic": ("Bitcoin transactions (Elliptic, 46,564 labelled)", _load_elliptic),
    "creditcard": ("Credit-card payments (European cardholders, 284,807)", _load_creditcard),
    "synthetic": ("Synthetic sample (20,000 rows)", _load_synthetic),
}


def _models(seed: int) -> dict[str, tuple[bool, Callable[[PreparedSplit], np.ndarray]]]:
    """name -> (is_quantum, fit-and-score function returning test probabilities)."""

    def sk(clf: Any) -> Callable[[PreparedSplit], np.ndarray]:
        def run(s: PreparedSplit) -> np.ndarray:
            clf.fit(s.X_train, s.y_train)
            return clf.predict_proba(s.X_test)[:, 1]
        return run

    out: dict[str, tuple[bool, Callable[[PreparedSplit], np.ndarray]]] = {
        qnn_name(4, 5): (True, lambda s: qnn_scores(s, seed=seed, ensemble=5)),
        qnn_name(4, 1): (True, lambda s: qnn_scores(s, seed=seed, ensemble=1)),
    }
    for name, clf in classical_models(seed).items():
        out[name] = (False, sk(clf))
    out["Small neural network, 8 hidden (classical)"] = (
        False, sk(MLPClassifier(hidden_layer_sizes=(8,), max_iter=300, random_state=seed)))
    try:
        from xgboost import XGBClassifier

        out["XGBoost (classical)"] = (False, lambda s: XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.1, eval_metric="aucpr", random_state=seed,
            scale_pos_weight=float((s.y_train == 0).sum() / max(1, s.y_train.sum())), n_jobs=-1,
        ).fit(s.X_train, s.y_train).predict_proba(s.X_test)[:, 1])
    except ImportError:
        pass
    return out


def rank_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort by fraud caught in the top 1%, then PR-AUC; equal on both = same rank."""
    rows = sorted(rows, key=lambda r: (-r["caught_1pct"], -r["pr_auc"]))
    for i, r in enumerate(rows):
        same = i and (r["caught_1pct"], round(r["pr_auc"], 3)) == (rows[i - 1]["caught_1pct"],
                                                                   round(rows[i - 1]["pr_auc"], 3))
        r["rank"] = rows[i - 1]["rank"] if same else i + 1
    return rows


def benchmark_dataset(name: str, seed: int = 42) -> dict[str, Any]:
    """Run every model on one dataset's time split and return its ranked table."""
    desc, loader = DATASETS[name]
    df, label, tcol = loader()
    s = prepare_split(df, label, tcol, seed=seed, max_rows=None)
    total = float((s.amount_test * s.y_test).sum()) if s.amount_test is not None else 0.0
    rows = []
    for model, (quantum, fn) in _models(seed).items():
        t0 = time.time()
        scores = fn(s)
        m = _evaluate(s.y_test, scores)
        a1, a5 = m[rate_label(PILOT_RATES[0])], m[rate_label(PILOT_RATES[1])]
        rows.append({"model": model, "quantum": quantum, "caught_1pct": a1["caught"],
                     "recall_1pct": a1["recall"], "precision_1pct": a1["precision"],
                     "recall_5pct": a5["recall"], "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"],
                     "seconds": round(time.time() - t0, 1)})
        if s.amount_test is not None and total > 0:
            weight = qnn_odds_weight(s.y_train) if quantum else (
                1.0 if model.startswith("Small neural network") else balance_weight(s.y_train))
            money = money_stats(s.y_test, scores, s.amount_test, weight, PILOT_RATES[0])
            rows[-1].update(amount_1pct=money["value"] / total, amount_by_loss_1pct=money["value_by_loss"] / total,
                            caught_by_loss_1pct=money["caught_by_loss"])
        print(f"[{name}] {model}: top1% {a1['caught']} PR-AUC {m['pr_auc']:.3f}", flush=True)
    alerts = max(1, int(round(0.01 * len(s.y_test))))
    return {"description": desc, "split": s.split, "n_test": len(s.y_test),
            "fraud_test": int(s.y_test.sum()), "alerts_1pct": alerts,
            "max_caught_1pct": int(min(alerts, s.y_test.sum())), "rows": rank_rows(rows)}


def build_leaderboard(names: list[str], seed: int = 42) -> dict[str, Any]:
    """Benchmark each dataset; a dataset that fails to load is reported, not fatal."""
    out: dict[str, Any] = {"updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                           "commit": os.environ.get("GITHUB_SHA", "")[:7], "seed": seed,
                           "datasets": {}, "errors": {}, "disclaimer": DISCLAIMER}
    for n in names:
        try:
            out["datasets"][n] = benchmark_dataset(n, seed)
        except Exception as exc:  # network hiccup on one source shouldn't drop the others
            out["errors"][n] = f"{type(exc).__name__}: {exc}"
            print(f"[{n}] failed: {exc}", flush=True)
    return out


def leaderboard_markdown(lb: dict[str, Any]) -> str:
    """Human-readable leaderboard (used for LEADERBOARD.md and the app tab)."""
    if not lb or not lb.get("datasets"):
        return "No leaderboard results yet. They appear after the first scheduled run."
    lines = ["# QuantumWallop live leaderboard", "",
             f"Updated **{lb['updated_at'].replace('T', ' ').replace('Z', ' UTC')}**"
             + (f" from commit `{lb['commit']}`" if lb.get("commit") else "")
             + ". Every model trains on the earlier transactions and is tested on the later ones. "
             "Ranked by known fraud caught when reviewing the riskiest 1%, then PR-AUC."]
    for d in lb["datasets"].values():
        lines += ["", f"## {d['description']}", "",
                  f"{d['n_test']:,} test transactions, {d['fraud_test']:,} known fraud. Top 1% = "
                  f"{d['alerts_1pct']:,} alerts; the most any model can catch there is {d['max_caught_1pct']:,}.", "",
                  "| Rank | Model | Fraud caught (top 1%) | Alerts that were fraud | Caught in top 5% | PR-AUC |",
                  "|---|---|---|---|---|---|"]
        for r in d["rows"]:
            name = f"**{r['model']}**" if r["quantum"] else r["model"]
            lines.append(f"| {r['rank']} | {name} | {r['caught_1pct']:,} ({r['recall_1pct']:.1%}) | "
                         f"{r['precision_1pct']:.0%} | {r['recall_5pct']:.1%} | {r['pr_auc']:.3f} |")
        paid = [r for r in d["rows"] if "amount_1pct" in r]
        if paid:
            lines += ["", "Share of the fraud **amount** in the top 1%, reviewing the riskiest first or the highest "
                      "expected loss (risk x amount) first:", "",
                      "| Model | Riskiest first | Expected loss first | Cases caught that way |", "|---|---|---|---|"]
            for r in sorted(paid, key=lambda r: -r["amount_by_loss_1pct"]):
                name = f"**{r['model']}**" if r["quantum"] else r["model"]
                lines.append(f"| {name} | {r['amount_1pct']:.1%} | {r['amount_by_loss_1pct']:.1%} "
                             f"| {r['caught_by_loss_1pct']:,} |")
    for n, err in lb.get("errors", {}).items():
        lines += ["", f"_{n}: not updated this run ({err[:120]})._"]
    lines += ["", f"<sub>{lb.get('disclaimer', DISCLAIMER)} Quantum models in bold.</sub>"]
    return "\n".join(lines)


def history_line(lb: dict[str, Any]) -> str:
    """One JSON line per run: the ranking of every model, for trends over time."""
    return json.dumps({"updated_at": lb["updated_at"], "commit": lb.get("commit", ""),
                       "datasets": {n: [{"model": r["model"], "rank": r["rank"], "caught_1pct": r["caught_1pct"],
                                         "pr_auc": round(r["pr_auc"], 4)} for r in d["rows"]]
                                    for n, d in lb["datasets"].items()}})


_CACHE: dict[str, Any] = {"at": 0.0, "data": None}


def fetch_leaderboard(url: str | None = None, ttl: float = 600.0) -> dict[str, Any] | None:
    """Latest published leaderboard (cached ``ttl`` seconds); None if unreachable."""
    if _CACHE["data"] is not None and time.time() - _CACHE["at"] < ttl:
        return _CACHE["data"]
    url = url or os.environ.get("LEADERBOARD_URL", DEFAULT_URL)
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:  # noqa: S310 (fixed https URL)
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return _CACHE["data"]
    _CACHE.update(at=time.time(), data=data)
    return data


def main(argv: list[str] | None = None) -> None:
    """CLI: run the benchmark and write leaderboard.json, LEADERBOARD.md and history.jsonl."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    p.add_argument("--out-dir", default="leaderboard")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    lb = build_leaderboard(a.datasets, a.seed)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "leaderboard.json").write_text(json.dumps(lb, indent=2))
    (out / "LEADERBOARD.md").write_text(leaderboard_markdown(lb) + "\n")
    if lb["datasets"]:
        with (out / "history.jsonl").open("a") as f:
            f.write(history_line(lb) + "\n")
    print(leaderboard_markdown(lb))
    if not lb["datasets"]:
        raise SystemExit("every dataset failed")


if __name__ == "__main__":
    main()
