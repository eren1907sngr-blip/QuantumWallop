"""Write the real model data behind the website: ``ranks.js``, ``circuit.js`` and ``report.html``.

Trains the leaderboard's models on the Elliptic time split and stores, for every model, the order in
which it would hand the test transactions to a reviewer, plus one illicit/licit bit per transaction.
No features and no transaction ids are stored. ``circuit.js`` holds
one trained circuit (rotation weights and final layer) and the four rotation angles of three example
transactions, so the page can run it. ``report.html`` is the pilot report for the same split. Run it again after a model change::

    python scripts/build_site_data.py

Research demo, not financial advice.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.leaderboard import DATASETS  # noqa: E402
from src.pilot import (  # noqa: E402
    BOOSTING_NAME,
    PreparedSplit,
    _train_qnn,
    build_result,
    classical_models,
    prepare_split,
    qnn_name,
    qnn_scores,
)
from src.pilot_html import report_html  # noqa: E402


def b64(a: np.ndarray) -> str:
    """Little-endian bytes of ``a`` as base64 text."""
    return base64.b64encode(a.tobytes()).decode()


def circuit_data(s: PreparedSplit, order: np.ndarray, seed: int, max_train_rows: int = 15_000) -> dict:
    """The ensemble's first circuit, trained as ``qnn_scores`` does, and three transactions to run through it."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(s.y_train))
    if len(idx) > max_train_rows:
        pos = idx[s.y_train == 1]
        neg = rng.choice(idx[s.y_train == 0], size=max_train_rows - len(pos), replace=False)
        idx = np.concatenate([pos, neg])
    model = _train_qnn(s.X_train[idx], s.y_train[idx], 4, 2, 4, seed, reupload=True)
    with torch.no_grad():
        x = torch.tensor(s.X_test, dtype=torch.float32)
        angles, score = model.encode(x).numpy(), model.predict_proba(x).numpy().ravel()
    illicit = [p for p in range(len(order)) if s.y_test[order[p]] == 1]
    licit = [p for p in range(len(order)) if s.y_test[order[p]] == 0]
    places = {"caught": illicit[0], "legitimate": licit[len(licit) // 2], "missed": illicit[int(len(illicit) * 0.9)]}
    return {
        "weights": model.qlayer.weights.detach().numpy().round(5).tolist(),
        "head": model.head.weight.detach().numpy().ravel().round(5).tolist(),
        "bias": round(float(model.head.bias.detach()), 5),
        "examples": {k: {"rank": p + 1, "angles": angles[order[p]].round(5).tolist(),
                         "score": round(float(score[order[p]]), 4)} for k, p in places.items()},
    }


def main(seed: int = 42) -> None:
    """Train, rank and write the file; prints what each model caught in its first 140."""
    df, label, time_column = DATASETS["elliptic"][1]()
    s = prepare_split(df, label, time_column, seed=seed, max_rows=None)
    scores = {"quantum": qnn_scores(s, seed=seed, ensemble=5)}
    for name, clf in classical_models(seed).items():
        key = "boosting" if name == BOOSTING_NAME else "logistic"
        scores[key] = clf.fit(s.X_train, s.y_train).predict_proba(s.X_test)[:, 1]
    y = s.y_test.astype(np.uint8)
    orders = {k: np.argsort(-v, kind="stable").astype("<u2") for k, v in scores.items()}
    for k, o in orders.items():
        print(k, "first 140:", int(y[o[:140]].sum()), " first 699:", int(y[o[:699]].sum()))
    data = {"n": len(y), "illicit": int(y.sum()), "bits": b64(np.packbits(y)), **{k: b64(o) for k, o in orders.items()}}
    out = ROOT / "site" / "assets" / "ranks.js"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("// Made by scripts/build_site_data.py\nwindow.RANKS = " + json.dumps(data) + ";\n")
    circuit = circuit_data(s, orders["quantum"], seed)
    (out.parent / "circuit.js").write_text("// Made by scripts/build_site_data.py\nwindow.CIRCUIT = "
                                           + json.dumps(circuit, indent=1) + ";\n")
    names = {"quantum": qnn_name(4, 5), "boosting": BOOSTING_NAME, "logistic": "Logistic regression (classical)"}
    (ROOT / "site" / "report.html").write_text(report_html(build_result(s, {names[k]: v for k, v in scores.items()})))
    print(circuit["examples"])
    print(out.relative_to(ROOT), out.stat().st_size, "bytes", len(y), int(y.sum()))


if __name__ == "__main__":
    main()
