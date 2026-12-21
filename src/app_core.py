"""Chat logic for the QuantumWallop web app (UI-independent, so it is unit-testable).

A conversation lives in a shared *room*: every phone, laptop or tab that opens the same
room sees the same messages, so you can talk to the model from several devices at once.
"""

from __future__ import annotations

import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pennylane as qml
import torch

from .model import HybridQNN, ModelConfig

HELP = """**Things you can say**
- `example fraud` / `example normal`: score a real held-out transaction
- `random`: score a random transaction
- a list of numbers, e.g. `0.3, -1.2, 0.8, 2.1`: score your own features
  (either all raw dataset columns, or the {n} already-reduced features)
- `circuit`: draw the quantum circuit
- `info`: model, backend and test metrics
- `help`: this message

_Research demo only. Not financial advice._"""


# ---------------------------------------------------------------- shared rooms
@dataclass
class Room:
    messages: list[dict[str, str]] = field(default_factory=list)
    updated: float = field(default_factory=time.time)


class RoomStore:
    """Thread-safe in-memory chat rooms shared by every connected device."""

    def __init__(self, max_messages: int = 200) -> None:
        self._rooms: dict[str, Room] = {}
        self._lock = threading.Lock()
        self.max_messages = max_messages

    @staticmethod
    def normalize(name: str) -> str:
        name = re.sub(r"[^a-z0-9_-]", "", (name or "").strip().lower())
        return name or "main"

    def get(self, name: str) -> list[dict[str, str]]:
        with self._lock:
            return list(self._rooms.get(self.normalize(name), Room()).messages)

    def append(self, name: str, role: str, content: str) -> None:
        with self._lock:
            room = self._rooms.setdefault(self.normalize(name), Room())
            room.messages.append({"role": role, "content": content})
            room.messages = room.messages[-self.max_messages:]
            room.updated = time.time()

    def clear(self, name: str) -> None:
        with self._lock:
            self._rooms.pop(self.normalize(name), None)


# ---------------------------------------------------------------- model loading
@dataclass
class LoadedModel:
    model: HybridQNN
    prep: dict[str, torch.Tensor]
    examples: dict[str, torch.Tensor]
    metrics: dict[str, Any]
    source: str

    @property
    def n_inputs(self) -> int:
        return self.model.cfg.in_features

    @property
    def n_raw(self) -> int:
        return int(self.prep["scaler_mean"].numel()) if "scaler_mean" in self.prep else self.n_inputs


def _from_checkpoint(path: str | Path, source: str) -> LoadedModel:
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    cfg = dict(ckpt["config"])
    # The app runs on CPU hosts (e.g. free HF Spaces): fall back from GPU-only devices.
    if cfg.get("device", "default.qubit") not in ("default.qubit", "lightning.qubit"):
        cfg["device"] = "default.qubit"
        cfg["diff_method"] = "auto"
    model = HybridQNN(ModelConfig(**cfg))
    state = ckpt["state_dict"]
    if "qlayer.weights" in state and state["qlayer.weights"].shape != model.qlayer.weights.shape:
        raise ValueError("checkpoint was trained with the CUDA-Q layer; retrain with a PennyLane device for the app")
    model.load_state_dict(state)
    model.eval()
    return LoadedModel(model, ckpt.get("preprocessing", {}), ckpt.get("examples", {}),
                       ckpt.get("metrics", {}), source)


def _demo_model() -> LoadedModel:
    """No trained weights available: train a tiny model on synthetic data (a few seconds)."""
    from .train import train

    out = Path(os.environ.get("QW_DEMO_DIR", "/tmp/quantumwallop_demo"))
    cfg = {
        "data": {"source": "synthetic", "max_samples": 3000, "test_size": 0.2, "val_size": 0.2,
                 "reduction": "pca", "label_column": "Class"},
        "model": {"n_qubits": 4, "n_layers": 2, "entangler": "strong", "diff_method": "auto",
                  "device": "default.qubit"},
        "train": {"epochs": 3, "batch_size": 64, "lr": 0.02, "seed": 0, "output_dir": str(out)},
    }
    train(cfg)
    return _from_checkpoint(out / "model.pt", "demo model trained on synthetic data at startup")


#: Published credit-card model, used when ``HF_REPO_ID`` is not set.
DEFAULT_HF_REPO = "EroSngr1907/QuantumWallop"


def load_model() -> LoadedModel:
    """Load weights: ``QW_CHECKPOINT`` path, else the Hub repo, else a demo model.

    The Hub repo is ``HF_REPO_ID`` if set, otherwise :data:`DEFAULT_HF_REPO`.
    Set ``HF_REPO_ID=demo`` (or ``none``) to skip the Hub and train the synthetic demo.
    """
    local = os.environ.get("QW_CHECKPOINT", "outputs/model.pt")
    if Path(local).exists():
        return _from_checkpoint(local, f"local checkpoint {local}")
    repo = os.environ.get("HF_REPO_ID", "").strip() or DEFAULT_HF_REPO
    if repo.lower() not in {"demo", "none"}:
        try:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(repo, "model.pt", token=os.environ.get("HF_TOKEN"))
            return _from_checkpoint(path, f"Hugging Face model {repo}")
        except Exception as exc:  # network / missing file: fall back to demo
            print(f"Could not load {repo} from the Hub ({exc}); using demo model.")
    return _demo_model()


# ---------------------------------------------------------------- chat brain
def preprocess(lm: LoadedModel, values: list[float]) -> torch.Tensor:
    """Map user numbers to model inputs: raw columns get scaler (+PCA); reduced ones pass through."""
    x = torch.tensor(values, dtype=torch.float32)
    is_raw = "scaler_mean" in lm.prep and len(values) == lm.n_raw and (
        lm.n_raw != lm.n_inputs or "pca_components" not in lm.prep)
    if is_raw:
        x = (x - lm.prep["scaler_mean"]) / lm.prep["scaler_scale"]
        if "pca_components" in lm.prep:
            x = (x - lm.prep["pca_mean"]) @ lm.prep["pca_components"].T
    elif len(values) != lm.n_inputs:
        raise ValueError(f"expected {lm.n_inputs} reduced features or {lm.n_raw} raw columns, got {len(values)}")
    return x.unsqueeze(0)


def verdict(lm: LoadedModel, x: torch.Tensor, label: str = "") -> str:
    with torch.no_grad():
        q = lm.model.quantum_features(x)[0]
        p = float(torch.sigmoid(lm.model.head(q.unsqueeze(0))).squeeze())
    level = "🚨 **High risk**" if p >= 0.7 else "⚠️ **Elevated risk**" if p >= 0.4 else "✅ **Low risk**"
    zs = ", ".join(f"{v:+.2f}" for v in q.tolist())
    head = f"{label}\n\n" if label else ""
    return (f"{head}{level}: fraud probability **{p:.1%}**\n\n"
            f"Quantum readout ⟨Z⟩ per qubit: `{zs}`")


def info(lm: LoadedModel) -> str:
    c = lm.model.cfg
    test = lm.metrics.get("test", {}) if isinstance(lm.metrics, dict) else {}
    def f(k: str) -> str:
        v = test.get(k)
        return f"{v:.4f}" if isinstance(v, float) else "n/a"
    return (f"**QuantumWallop** · {c.n_qubits} qubits · {c.n_layers} layers · `{c.entangler}` entangler\n\n"
            f"Simulator: `{c.device}` · Weights: {lm.source}\n\n"
            f"Test ROC-AUC {f('roc_auc')} · PR-AUC {f('pr_auc')}")


def circuit(lm: LoadedModel) -> str:
    c = lm.model.cfg
    drawing = qml.draw(lm.model.qlayer.qnode, level="device")(
        torch.zeros(c.n_qubits), lm.model.qlayer.weights.detach())
    return f"```\n{drawing}\n```"


NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def respond(lm: LoadedModel, text: str) -> str:
    """Turn one user message into the assistant's reply."""
    t = (text or "").strip().lower()
    if not t or t in {"help", "?", "hi", "hello", "hey", "merhaba", "selam"}:
        return ("Hi! I'm QuantumWallop, a hybrid quantum-classical fraud detector.\n\n"
                + HELP.format(n=lm.n_inputs))
    if t.startswith("example"):
        kind = "fraud" if "fraud" in t else "normal"
        rows = lm.examples.get(kind)
        if rows is None or len(rows) == 0:
            return f"No stored {kind} examples in this checkpoint. Try `random`."
        i = random.randrange(len(rows))
        return verdict(lm, rows[i:i + 1], f"Held-out **{kind}** transaction #{i + 1} (true label: {kind})")
    if t.startswith("random"):
        x = torch.randn(1, lm.n_inputs) * 1.5
        return verdict(lm, x, "Random transaction")
    if t.startswith("circuit"):
        return circuit(lm)
    if t.startswith(("info", "model", "metrics", "about")):
        return info(lm)
    nums = [float(n) for n in NUM_RE.findall(t)]
    if len(nums) >= 2:
        try:
            return verdict(lm, preprocess(lm, nums), f"Your transaction ({len(nums)} values)")
        except ValueError as exc:
            return f"Couldn't score that: {exc}."
    return "I didn't catch that.\n\n" + HELP.format(n=lm.n_inputs)
