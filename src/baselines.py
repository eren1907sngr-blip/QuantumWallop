"""Classical baselines on exactly the same splits as the hybrid QNN.

An honest comparison is what makes a quantum ML result credible. This trains logistic
regression, a small MLP with the same parameter budget as the hybrid model, and XGBoost
(if installed) on the same preprocessed data, and reports test ROC-AUC / PR-AUC::

    python -m src.baselines                      # same config.yaml / CLI flags as src.train
    python -m src.baselines --source synthetic
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier

from .config import parse_config
from .data import load_data
from .metrics import fraud_caught_at_alert_rates


def run_baselines(cfg: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Fit each baseline on train, report metrics on test. Returns ``{name: metrics}``."""
    seed = int(cfg["train"]["seed"])
    data = load_data(cfg["data"], n_qubits=int(cfg["model"]["n_qubits"]), seed=seed)
    pw = data.pos_weight
    models: dict[str, Any] = {
        "logistic_regression": LogisticRegression(class_weight="balanced", max_iter=2000),
        "mlp_tiny": MLPClassifier(hidden_layer_sizes=(int(cfg["model"]["n_qubits"]),),
                                  max_iter=500, random_state=seed),
    }
    try:
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                                          scale_pos_weight=pw, eval_metric="aucpr",
                                          random_state=seed, n_jobs=-1)
    except ImportError:
        print("xgboost not installed; skipping (pip install xgboost)")

    results: dict[str, dict[str, Any]] = {}
    for name, model in models.items():
        model.fit(data.X_train, data.y_train)
        probs = model.predict_proba(data.X_test)[:, 1]
        results[name] = {"roc_auc": float(roc_auc_score(data.y_test, probs)),
                         "pr_auc": float(average_precision_score(data.y_test, probs)),
                         "fraud_caught_at_alert_rate": fraud_caught_at_alert_rates(data.y_test, probs)}
        print(f"{name:22s} ROC-AUC {results[name]['roc_auc']:.4f}  PR-AUC {results[name]['pr_auc']:.4f}")
    return results


def main(argv: list[str] | None = None) -> None:
    cfg = parse_config("Classical baselines for QuantumWallop", argv)
    results = run_baselines(cfg)
    out = Path(cfg["train"]["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "baselines.json").write_text(json.dumps(results, indent=2))
    print("wrote", out / "baselines.json")


if __name__ == "__main__":
    main()
