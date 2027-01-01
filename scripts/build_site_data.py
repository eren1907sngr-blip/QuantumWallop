"""Write ``site/assets/ranks.js``: the real review lists behind the website's opening picture.

Trains the leaderboard's models on the Elliptic time split and stores, for every model, the order in
which it would hand the test transactions to a reviewer, plus one illicit/licit bit per transaction.
No features and no transaction ids are stored. Run it again after a model change::

    python scripts/build_site_data.py

Research demo, not financial advice.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.leaderboard import DATASETS  # noqa: E402
from src.pilot import BOOSTING_NAME, classical_models, prepare_split, qnn_scores  # noqa: E402


def b64(a: np.ndarray) -> str:
    """Little-endian bytes of ``a`` as base64 text."""
    return base64.b64encode(a.tobytes()).decode()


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
    print(out.relative_to(ROOT), out.stat().st_size, "bytes", len(y), int(y.sum()))


if __name__ == "__main__":
    main()
