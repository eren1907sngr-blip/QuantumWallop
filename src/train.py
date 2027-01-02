"""Train the hybrid QNN.

Example::

    python -m src.train                          # defaults from config.yaml
    python -m src.train --source synthetic --epochs 2 --n_qubits 4 --n_layers 2
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from .config import parse_config
from .data import DataBundle, load_data, make_loader
from .metrics import fraud_caught_at_alert_rates, risk_cutoffs
from .model import HybridQNN, ModelConfig


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module,
             business: bool = False) -> dict[str, Any]:
    """Return loss, ROC-AUC and PR-AUC (average precision) over a loader.

    With ``business=True`` also the share of fraud caught when reviewing the riskiest
    0.5% / 1% / 5% of transactions (``fraud_caught_at_alert_rate``).
    """
    model.eval()
    logits, labels, total_loss, n = [], [], 0.0, 0
    for xb, yb in loader:
        out = model(xb)
        total_loss += float(loss_fn(out, yb)) * len(yb)
        n += len(yb)
        logits.append(out)
        labels.append(yb)
    probs = torch.sigmoid(torch.cat(logits)).numpy()
    y = torch.cat(labels).numpy()
    has_both = 0 < y.sum() < len(y)
    out: dict[str, Any] = {
        "loss": total_loss / max(n, 1),
        "roc_auc": float(roc_auc_score(y, probs)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(y, probs)) if has_both else float("nan"),
    }
    if business:
        out["fraud_caught_at_alert_rate"] = fraud_caught_at_alert_rates(y, probs)
    return out


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray) -> np.ndarray:
    """Fraud probability of each preprocessed row."""
    model.eval()
    return torch.cat([torch.sigmoid(model(part)) for part in torch.as_tensor(X, dtype=torch.float32).split(4096)]).numpy()


def measure_risk_levels(model: nn.Module, data: DataBundle) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Cut-offs from the validation rows, and the same with how well they hold on the test rows."""
    levels = risk_cutoffs(data.y_val, predict(model, data.X_val))
    p_test, y_test = predict(model, data.X_test), data.y_test.astype(int)
    return levels, {
        name: {**v, "test_share": float((p_test >= v["cutoff"]).mean()),
               "test_fraud_caught": float((p_test[y_test == 1] >= v["cutoff"]).mean()) if y_test.any() else float("nan")}
        for name, v in levels.items()}


def save_checkpoint(path: Path, model: HybridQNN, data: DataBundle, metrics: dict[str, Any],
                    risk_levels: dict[str, dict[str, float]] | None = None) -> None:
    """Save weights + model config + preprocessing parameters (plain tensors, no pickled objects)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    prep = {
        "scaler_mean": torch.tensor(data.scaler.mean_, dtype=torch.float32),
        "scaler_scale": torch.tensor(data.scaler.scale_, dtype=torch.float32),
    }
    if data.pca is not None:
        prep["pca_components"] = torch.tensor(data.pca.components_, dtype=torch.float32)
        prep["pca_mean"] = torch.tensor(data.pca.mean_, dtype=torch.float32)
    # A few held-out test rows (already preprocessed) so demos/the chat app can show real examples.
    fraud_idx = np.where(data.y_test == 1)[0][:5]
    normal_idx = np.where(data.y_test == 0)[0][:5]
    examples = {
        "fraud": torch.tensor(data.X_test[fraud_idx], dtype=torch.float32),
        "normal": torch.tensor(data.X_test[normal_idx], dtype=torch.float32),
    }
    # Names of the model's input features (PCA components when reduction is on), for explanations.
    names = ([f"PC{i + 1}" for i in range(model.cfg.in_features)] if data.pca is not None
             else list(data.feature_names))
    torch.save({"state_dict": model.state_dict(), "config": model.cfg.to_dict(),
                "preprocessing": prep, "metrics": metrics, "examples": examples, "risk_levels": risk_levels or {},
                "feature_names": names, "raw_feature_names": list(data.feature_names)}, path)


def train(cfg: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Run training end-to-end and return final metrics. Writes artifacts to ``output_dir``."""
    tcfg, mcfg, dcfg = cfg["train"], cfg["model"], cfg["data"]
    set_seed(int(tcfg["seed"]))
    out_dir = Path(tcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_data(dcfg, n_qubits=int(mcfg["n_qubits"]), seed=int(tcfg["seed"]))
    print(f"train={len(data.y_train)} val={len(data.y_val)} test={len(data.y_test)} "
          f"features={data.n_features} fraud_rate={data.y_train.mean():.4f}")

    model = HybridQNN(ModelConfig(
        in_features=data.n_features, n_qubits=int(mcfg["n_qubits"]),
        n_layers=int(mcfg["n_layers"]), entangler=mcfg["entangler"],
        diff_method=mcfg["diff_method"], device=mcfg.get("device", "default.qubit"),
        reupload=bool(mcfg.get("reupload", False)),
    ))
    bs = int(tcfg["batch_size"])
    train_loader = make_loader(data.X_train, data.y_train, bs, shuffle=True)
    val_loader = make_loader(data.X_val, data.y_val, bs, shuffle=False)
    test_loader = make_loader(data.X_test, data.y_test, bs, shuffle=False)

    # pos_weight ** exponent: 1.0 = full class balancing, 0.5 = sqrt (gentler, more stable), 0 = none.
    pos_weight = data.pos_weight ** float(tcfg.get("pos_weight_exponent", 1.0))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]))

    best_pr, history = -1.0, []
    ckpt_path = out_dir / "model.pt"
    for epoch in range(1, int(tcfg["epochs"]) + 1):
        model.train()
        t0, running, n = time.time(), 0.0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(yb)
            n += len(yb)
        val = evaluate(model, val_loader, loss_fn)
        row = {"epoch": epoch, "train_loss": running / n, **{f"val_{k}": v for k, v in val.items()},
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        print(json.dumps(row))
        score = val["pr_auc"] if not np.isnan(val["pr_auc"]) else -val["loss"]
        if score > best_pr:
            best_pr = score
            save_checkpoint(ckpt_path, model, data, {"best_epoch": epoch, **row})

    best = torch.load(ckpt_path, weights_only=True)
    model.load_state_dict(best["state_dict"])
    test = evaluate(model, test_loader, loss_fn, business=True)
    metrics = {"test": test, "best_epoch": best["metrics"]["best_epoch"], "history": history,
               "pos_weight": data.pos_weight, "config": cfg}
    levels, metrics["risk_levels"] = measure_risk_levels(model, data)
    save_checkpoint(ckpt_path, model, data, metrics, levels)
    (out_dir / "config.json").write_text(json.dumps(model.cfg.to_dict(), indent=2))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print("test:", json.dumps(test))
    print("risk levels:", json.dumps(metrics["risk_levels"]))
    return metrics


def main(argv: list[str] | None = None) -> None:
    train(parse_config("Train the QuantumWallop hybrid QNN", argv))


if __name__ == "__main__":
    main()
