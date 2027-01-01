"""Classical baselines on an NVIDIA GPU with cuML, without changing the scikit-learn code.

Run the same file twice and compare the seconds and the scores::

    python examples/cuml_baseline.py                           # scikit-learn on the CPU
    python -m cuml.accel --profile examples/cuml_baseline.py   # NVIDIA GPU; prints what ran where

Uses every row and feature of the credit-card data by default, because a GPU only pays off on
larger tables. Scores should be close, not identical. Takes the same flags as ``src.train``
(``--source synthetic`` works offline). Research example, not financial advice.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import parse_config  # noqa: E402
from src.data import load_data  # noqa: E402


def main() -> None:
    cfg = parse_config(__doc__.splitlines()[0], ["--max_samples", "0", "--reduction", "none", *sys.argv[1:]])
    seed = int(cfg["train"]["seed"])
    data = load_data(cfg["data"], n_qubits=int(cfg["model"]["n_qubits"]), seed=seed)
    print(f"{len(data.y_train)} training rows, {data.n_features} features")
    models = {
        "logistic regression": LogisticRegression(class_weight="balanced", max_iter=2000),  # as in src/baselines.py
        "random forest": RandomForestClassifier(n_estimators=200, max_depth=12, random_state=seed, n_jobs=-1),
    }
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(data.X_train, data.y_train)
        seconds = time.perf_counter() - start
        probs = model.predict_proba(data.X_test)[:, 1]
        print(f"{name:20s} fit {seconds:7.2f} s  ROC-AUC {roc_auc_score(data.y_test, probs):.4f}"
              f"  PR-AUC {average_precision_score(data.y_test, probs):.4f}")


if __name__ == "__main__":
    main()
