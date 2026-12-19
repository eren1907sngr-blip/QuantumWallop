"""Smoke tests: forward/backward through the hybrid quantum layer, data pipeline, tiny training run."""

from __future__ import annotations

import pytest
import torch

from src.data import load_raw, preprocess
from src.model import HybridQNN, ModelConfig


@pytest.mark.parametrize("entangler", ["strong", "basic"])
def test_forward_backward(entangler: str) -> None:
    torch.manual_seed(0)
    model = HybridQNN(ModelConfig(in_features=10, n_qubits=4, n_layers=2, entangler=entangler))
    x = torch.randn(8, 10)
    logits = model(x)
    assert logits.shape == (8,)
    assert torch.isfinite(logits).all()

    q = model.quantum_features(x)
    assert q.shape == (8, 4)
    assert (q.abs() <= 1.0 + 1e-6).all()

    loss = torch.nn.BCEWithLogitsLoss()(logits, torch.randint(0, 2, (8,)).float())
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"no gradient for {name}"
    assert model.qlayer.weights.grad.abs().sum() > 0, "quantum weights received zero gradient"


def test_preprocess_synthetic() -> None:
    X, y = load_raw({"source": "synthetic"})
    data = preprocess(X, y, n_qubits=4, reduction="pca", max_samples=2000)
    assert data.n_features == 4
    assert data.pos_weight > 1.0
    assert 0 < data.y_test.sum() < len(data.y_test)


def test_tiny_training_run(tmp_path) -> None:
    from src.train import train

    cfg = {
        "data": {"source": "synthetic", "max_samples": 600, "test_size": 0.2, "val_size": 0.2,
                 "reduction": "pca", "label_column": "Class"},
        "model": {"n_qubits": 4, "n_layers": 1, "entangler": "strong", "diff_method": "backprop"},
        "train": {"epochs": 1, "batch_size": 64, "lr": 0.01, "seed": 0, "output_dir": str(tmp_path)},
    }
    metrics = train(cfg)
    assert (tmp_path / "model.pt").exists()
    assert "roc_auc" in metrics["test"]


def test_lightning_cpu_backend() -> None:
    """Same model on the C++ Lightning simulator (adjoint gradients)."""
    pytest.importorskip("pennylane_lightning")
    model = HybridQNN(ModelConfig(in_features=6, n_qubits=4, n_layers=1, device="lightning.qubit"))
    logits = model(torch.randn(4, 6))
    assert logits.shape == (4,)
    logits.sum().backward()
    assert model.qlayer.weights.grad is not None


def test_resolve_diff_method() -> None:
    from src.model import resolve_diff_method

    assert resolve_diff_method("default.qubit", "auto") == "backprop"
    assert resolve_diff_method("lightning.gpu", "auto") == "adjoint"
    assert resolve_diff_method("lightning.qubit", "backprop") == "adjoint"


def test_cudaq_backend() -> None:
    """Native CUDA-Q circuit (CPU fallback here) with parameter-shift gradients."""
    pytest.importorskip("cudaq")
    torch.manual_seed(0)
    model = HybridQNN(ModelConfig(in_features=5, n_qubits=3, n_layers=1, device="cudaq.cpu"))
    logits = model(torch.randn(2, 5))
    assert logits.shape == (2,)
    logits.sum().backward()
    assert model.qlayer.weights.grad.abs().sum() > 0
    assert model.encoder.weight.grad is not None


def test_baselines_synthetic(tmp_path) -> None:
    from src.baselines import run_baselines

    cfg = {"data": {"source": "synthetic", "max_samples": 1500, "test_size": 0.2, "val_size": 0.2,
                    "reduction": "pca"},
           "model": {"n_qubits": 4}, "train": {"seed": 0, "output_dir": str(tmp_path)}}
    res = run_baselines(cfg)
    assert "logistic_regression" in res and 0.0 <= res["logistic_regression"]["roc_auc"] <= 1.0
