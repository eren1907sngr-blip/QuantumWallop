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


@pytest.mark.parametrize(("n_qubits", "n_layers", "entangler", "reupload"), [
    (1, 2, "strong", False), (2, 2, "strong", False), (2, 2, "basic", False), (3, 2, "basic", True),
    (4, 4, "strong", False), (4, 2, "strong", True),
])
def test_cudaq_matches_pennylane(n_qubits: int, n_layers: int, entangler: str, reupload: bool) -> None:
    """A checkpoint gives the same scores and gradients on CUDA-Q as on PennyLane."""
    pytest.importorskip("cudaq")
    torch.manual_seed(0)
    kwargs = {"in_features": 5, "n_qubits": n_qubits, "n_layers": n_layers, "entangler": entangler,
              "reupload": reupload}
    penny = HybridQNN(ModelConfig(**kwargs))
    native = HybridQNN(ModelConfig(**kwargs, device="cudaq.cpu"))
    native.load_state_dict(penny.state_dict())
    x = torch.randn(2, 5)
    out_penny, out_native = penny(x), native(x)
    assert torch.allclose(out_penny, out_native, atol=1e-5)
    out_penny.square().sum().backward()
    out_native.square().sum().backward()
    for a, b in zip(penny.parameters(), native.parameters(), strict=True):
        assert torch.allclose(a.grad, b.grad, atol=1e-5)


def test_baselines_synthetic(tmp_path) -> None:
    from src.baselines import run_baselines

    cfg = {"data": {"source": "synthetic", "max_samples": 1500, "test_size": 0.2, "val_size": 0.2,
                    "reduction": "pca"},
           "model": {"n_qubits": 4}, "train": {"seed": 0, "output_dir": str(tmp_path)}}
    res = run_baselines(cfg)
    assert "logistic_regression" in res and 0.0 <= res["logistic_regression"]["roc_auc"] <= 1.0


def _write_fake_elliptic(folder, n: int = 600, seed: int = 0) -> None:
    """Tiny CSVs in the real Elliptic layout (no header; txId, time_step, 165 features)."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    d = folder / "elliptic"
    d.mkdir(parents=True)
    feats = rng.normal(size=(n, 165))
    labels = rng.choice(["1", "2", "unknown"], size=n, p=[0.15, 0.55, 0.30])
    feats[labels == "1", :5] += 2.0  # make illicit rows separable
    tx = np.arange(1000, 1000 + n)
    steps = rng.integers(1, 50, size=n)
    pd.DataFrame(np.column_stack([tx, steps, feats])).to_csv(d / "elliptic_txs_features.csv", header=False, index=False)
    pd.DataFrame({"txId": tx, "class": labels}).to_csv(d / "elliptic_txs_classes.csv", index=False)


def test_elliptic_loader_and_temporal_split(tmp_path) -> None:
    _write_fake_elliptic(tmp_path)
    X, y = load_raw({"source": "elliptic", "cache_dir": str(tmp_path)})
    assert "time_step" in X.columns and "txId" not in X.columns
    assert X.shape[1] == 166
    assert set(y.unique()) <= {0, 1} and 0 < y.mean() < 0.5

    data = preprocess(X, y, n_qubits=4, split="temporal", temporal_cutoff=35)
    assert data.n_features == 4
    assert "time_step" not in data.feature_names
    n_test_expected = int((X["time_step"] >= 35).sum())
    assert len(data.y_test) == n_test_expected

    with pytest.raises(ValueError):
        preprocess(X.drop(columns=["time_step"]), y, n_qubits=4, split="temporal")


def test_model_card_with_baselines() -> None:
    from src.push_to_hub import render_model_card

    cfg = {"in_features": 165, "n_qubits": 4, "n_layers": 2, "entangler": "strong"}
    data_cfg = {"source": "elliptic", "split": "temporal", "temporal_cutoff": 35, "max_samples": 20000,
                "reduction": "none"}
    metrics = {"test": {"roc_auc": 0.88, "pr_auc": 0.5, "loss": 0.6}, "best_epoch": 5, "pos_weight": 8.0,
               "config": {"data": data_cfg}}
    card = render_model_card("user/QuantumWallop", cfg, metrics, {"xgboost": {"roc_auc": 0.95, "pr_auc": 0.82}})
    assert "| xgboost (classical) | 0.9500 | 0.8200 |" in card
    assert "temporal split" in card and "financial advice" in card
    assert "run `python -m src.baselines`" in render_model_card("user/QuantumWallop", cfg, metrics)


def test_relicense_keeps_the_rest_of_the_card() -> None:
    """An already published card gets the new license; its tags and results stay."""
    from src.push_to_hub import LICENSE_FIELDS, relicense_card

    old = "---\nlicense: mit\ntags:\n  - pennylane\n---\n\n# QW\n\n| PR-AUC | 0.64 |\n\n## Disclaimer\n\nResearch.\n"
    new = relicense_card(old)
    assert new.startswith(f"---\n{LICENSE_FIELDS}\ntags:\n  - pennylane\n---\n") and "license: mit" not in new
    assert "| PR-AUC | 0.64 |" in new and new.index("## License") < new.index("## Disclaimer")
    assert relicense_card(new) == new


def test_app_explanations_and_model_switch(tmp_path) -> None:
    """Chat replies name the main feature drivers, and a room can switch models."""
    from src.app_core import RoomStore, _from_checkpoint, explain, respond_in_room
    from src.train import train

    out = tmp_path / "run"
    train({"data": {"source": "synthetic", "max_samples": 400, "test_size": 0.25, "val_size": 0.25,
                    "reduction": "none", "label_column": "Class"},
           "model": {"n_qubits": 2, "n_layers": 1, "entangler": "basic", "diff_method": "auto",
                     "device": "default.qubit"},
           "train": {"epochs": 1, "batch_size": 64, "lr": 0.02, "seed": 0, "output_dir": str(out)}})
    lm = _from_checkpoint(out / "model.pt", "test")
    assert len(lm.feature_names) == lm.n_inputs
    drivers = explain(lm, lm.examples["fraud"][:1])
    assert len(drivers) == 3 and all(name in lm.feature_names for name, _, _ in drivers)

    rooms = RoomStore()
    models = {"card": lm}
    assert "Main drivers" in respond_in_room(models, rooms, "r", "example fraud")
    assert "isn't loaded" in respond_in_room(models, rooms, "r", "use bitcoin")
    lm2 = _from_checkpoint(out / "model.pt", "test2")
    lm2.label = "Bitcoin"
    models["bitcoin"] = lm2
    assert "Switched to **Bitcoin**" in respond_in_room(models, rooms, "r", "use btc")
    assert rooms.get_model("r") == "bitcoin" and rooms.get_model("other") == "card"


def test_cudaq_example_gradients() -> None:
    """The standalone CUDA-Q example's parameter-shift gradients match finite differences."""
    pytest.importorskip("cudaq")
    import importlib.util
    import pathlib

    import cudaq

    path = pathlib.Path(__file__).resolve().parents[1] / "examples" / "cudaq_fraud_qnn.py"
    spec = importlib.util.spec_from_file_location("cudaq_fraud_qnn", path)
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    cudaq.set_target("qpp-cpu")
    torch.manual_seed(0)
    feats = (torch.rand(2, 3, dtype=torch.float64) - 0.5)
    weights = torch.rand(9, dtype=torch.float64)
    def f(a, w):
        return ex.QuantumFunction.apply(a, w, 3, 1).double().sum()

    a, w = feats.clone().requires_grad_(True), weights.clone().requires_grad_(True)
    f(a, w).backward()
    eps = 1e-4
    for j in range(3):
        d = torch.zeros(9, dtype=torch.float64)
        d[j] = eps
        num = (f(feats, weights + d) - f(feats, weights - d)) / (2 * eps)
        assert abs(float(num) - float(w.grad[j])) < 1e-3
    d = torch.zeros_like(feats)
    d[1, 2] = eps
    num = (f(feats + d, weights) - f(feats - d, weights)) / (2 * eps)
    assert abs(float(num) - float(a.grad[1, 2])) < 1e-3


def test_reupload_circuit() -> None:
    """Data re-uploading builds, trains (gradients reach encoder + circuit) and differs from plain embedding."""
    from src.model import HybridQNN, ModelConfig

    torch.manual_seed(0)
    x = torch.randn(5, 6)
    m = HybridQNN(ModelConfig(in_features=6, n_qubits=3, n_layers=2, reupload=True))
    m(x).sum().backward()
    assert m.encoder.weight.grad.abs().sum() > 0 and m.qlayer.weights.grad.abs().sum() > 0
    plain = HybridQNN(ModelConfig(in_features=6, n_qubits=3, n_layers=2))
    plain.load_state_dict(m.state_dict())
    assert not torch.allclose(plain(x), m(x))
    # Old checkpoints (no "reupload" key) still load as the plain circuit.
    cfg = m.cfg.to_dict()
    cfg.pop("reupload")
    assert ModelConfig(**cfg).reupload is False


def test_train_passes_reupload(tmp_path) -> None:
    from src.train import train

    out = tmp_path / "ru"
    train({"data": {"source": "synthetic", "max_samples": 300, "test_size": 0.25, "val_size": 0.25,
                    "reduction": "none", "label_column": "Class"},
           "model": {"n_qubits": 2, "n_layers": 2, "entangler": "strong", "diff_method": "auto",
                     "device": "default.qubit", "reupload": True},
           "train": {"epochs": 1, "batch_size": 64, "lr": 0.02, "seed": 0, "output_dir": str(out)}})
    assert torch.load(out / "model.pt", weights_only=True)["config"]["reupload"] is True


@pytest.mark.parametrize("reupload", [False, True])
@pytest.mark.parametrize("n_qubits, n_layers", [(1, 2), (2, 2), (3, 4), (4, 2), (5, 5)])
def test_fast_circuit_matches_pennylane(n_qubits: int, n_layers: int, reupload: bool) -> None:
    """The PyTorch simulation gives PennyLane's values and gradients."""
    import pennylane as qml

    from src.fast_circuit import FastTorchLayer
    from src.model import build_qlayer

    torch.manual_seed(1)
    fast = build_qlayer(n_qubits, n_layers, reupload=reupload)
    assert isinstance(fast, FastTorchLayer) and list(fast.state_dict()) == ["weights"]
    slow = qml.qnn.TorchLayer(fast.qnode, {"weights": tuple(fast.weights.shape)})
    slow.load_state_dict(fast.state_dict())
    out, grads = [], []
    x0, w = torch.randn(6, n_qubits) * 2, torch.randn(6, n_qubits)
    for layer in (fast, slow):
        x = x0.clone().requires_grad_(True)
        z = layer(x)
        (z * w).sum().backward()
        out.append(z.detach().double())
        grads.append((x.grad, layer.weights.grad))
    assert torch.allclose(*out, atol=1e-5)
    for a, b in zip(*grads, strict=True):
        assert torch.allclose(a, b, atol=1e-5)


def test_risk_levels_can_be_added_to_a_trained_model(tmp_path):
    """Adding risk levels later gives the same levels as training does, and leaves the weights alone."""
    from src.config import parse_config
    from src.push_to_hub import add_risk_levels
    from src.train import train
    metrics = train(parse_config("t", ["--source", "synthetic", "--epochs", "1", "--max_samples", "600",
                                       "--output_dir", str(tmp_path)]))
    before = torch.load(tmp_path / "model.pt", weights_only=True)
    torch.save({**before, "risk_levels": {}}, tmp_path / "model.pt")
    levels = add_risk_levels(tmp_path)
    after = torch.load(tmp_path / "model.pt", weights_only=True)
    assert levels["high"]["cutoff"] == pytest.approx(metrics["risk_levels"]["high"]["cutoff"], abs=1e-5)
    assert after["risk_levels"]["elevated"]["cutoff"] == pytest.approx(before["risk_levels"]["elevated"]["cutoff"], abs=1e-5)
    assert all(torch.equal(v, after["state_dict"][k]) for k, v in before["state_dict"].items())
