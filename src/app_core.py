"""Chat logic for the QuantumWallop web app (UI-independent, so it is unit-testable).

A conversation lives in a shared *room*: every phone, laptop or tab that opens the same
room sees the same messages, so you can talk to the model from several devices at once.
"""

from __future__ import annotations

import os
import random
import math
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pennylane as qml
import torch

from .metrics import PLAIN_CUTOFFS
from .model import HybridQNN, ModelConfig

HELP = """**Things you can say**
- `use card` / `use bitcoin`: switch between the credit-card and the Bitcoin (Elliptic) model
- `example fraud` / `example normal`: score a real held-out transaction
- `random`: score a random transaction
- a list of numbers, e.g. `0.3, -1.2, 0.8, 2.1`: score your own features
  (either all raw dataset columns, or the {n} already-reduced features)
- `circuit`: draw the quantum circuit
- `info`: model, backend and test metrics
- `help`: this message

_Research demo only. Not financial advice._"""


#: Longest chat message kept (longer ones are cut), so one paste can't fill the server's memory.
MAX_MESSAGE_CHARS = 4000


# ---------------------------------------------------------------- shared rooms
@dataclass
class Room:
    messages: list[dict[str, str]] = field(default_factory=list)
    updated: float = field(default_factory=time.time)
    model: str = "card"


class RoomStore:
    """Thread-safe in-memory chat rooms shared by every connected device."""

    def __init__(self, max_messages: int = 200, max_rooms: int = 1000) -> None:
        self._rooms: dict[str, Room] = {}
        self._lock = threading.Lock()
        self.max_messages = max_messages
        self.max_rooms = max_rooms  # a public server must not grow without bound

    @staticmethod
    def normalize(name: str) -> str:
        name = re.sub(r"[^a-z0-9_-]", "", (name or "").strip().lower())
        return name or "main"

    def get(self, name: str) -> list[dict[str, str]]:
        with self._lock:
            return list(self._rooms.get(self.normalize(name), Room()).messages)

    def append(self, name: str, role: str, content: str) -> None:
        with self._lock:
            room = self._room(name)
            room.messages.append({"role": role, "content": content[:MAX_MESSAGE_CHARS]})
            room.messages = room.messages[-self.max_messages:]
            room.updated = time.time()

    def get_model(self, name: str) -> str:
        """Key of the model this room is talking to (``card`` unless switched)."""
        with self._lock:
            room = self._rooms.get(self.normalize(name))
            return room.model if room else "card"

    def set_model(self, name: str, key: str) -> None:
        with self._lock:
            self._room(name).model = key

    def _room(self, name: str) -> Room:
        """Get or create a room (caller holds the lock); evicts the least recently used one when full."""
        key = self.normalize(name)
        if key not in self._rooms and len(self._rooms) >= self.max_rooms:
            oldest = min(self._rooms, key=lambda k: self._rooms[k].updated)
            del self._rooms[oldest]
        return self._rooms.setdefault(key, Room())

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
    feature_names: list[str] = field(default_factory=list)
    label: str = "Credit-card fraud"
    raw_feature_names: list[str] = field(default_factory=list)
    risk_levels: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def cutoffs(self) -> tuple[float, float]:
        """Scores from which a transaction is high / elevated risk, measured in training (older models: 0.7 / 0.4)."""
        return tuple(self.risk_levels.get(k, {}).get("cutoff", d) for k, d in PLAIN_CUTOFFS.items())

    def risk(self, p: float) -> str:
        """``high`` / ``elevated`` / ``low`` for a fraud probability."""
        high, elevated = self.cutoffs
        return "high" if p >= high else "elevated" if p >= elevated else "low"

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
    prep = ckpt.get("preprocessing", {})
    names = list(ckpt.get("feature_names") or default_feature_names(cfg["in_features"], "pca_components" in prep))
    raw = list(ckpt.get("raw_feature_names") or [])
    return LoadedModel(model, prep, ckpt.get("examples", {}), ckpt.get("metrics", {}), source, names,
                       raw_feature_names=raw, risk_levels=dict(ckpt.get("risk_levels") or {}))


def default_feature_names(n: int, pca: bool = False) -> list[str]:
    """Input names for checkpoints saved before names were stored, from the known dataset layouts."""
    if pca:
        return [f"PC{i + 1}" for i in range(n)]
    if n == 30:  # OpenML creditcard: Time, V1..V28, Amount
        return ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    if n == 165:  # Elliptic: 93 local + 72 aggregated features (time step dropped)
        return [f"local_{i}" for i in range(93)] + [f"agg_{i}" for i in range(72)]
    return [f"x{i + 1}" for i in range(n)]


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


#: Published Bitcoin (Elliptic) model, used when ``HF_REPO_ID_BITCOIN`` is not set.
DEFAULT_HF_REPO_BITCOIN = "EroSngr1907/QuantumWallop-Elliptic"

MODEL_LABELS = {"card": "Credit-card fraud", "bitcoin": "Bitcoin illicit transactions (Elliptic)"}


def _from_hub(repo: str) -> LoadedModel | None:
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo, "model.pt", token=os.environ.get("HF_TOKEN"))
        return _from_checkpoint(path, f"Hugging Face model {repo}")
    except Exception as exc:  # network / missing file / incompatible checkpoint
        print(f"Could not load {repo} from the Hub ({exc}).")
        return None


def load_models() -> dict[str, LoadedModel]:
    """Every model the app can switch between: ``card`` always, ``bitcoin`` when it loads.

    ``HF_REPO_ID_BITCOIN=none`` turns the Bitcoin model off.
    """
    models = {"card": load_model()}
    if models["card"].source.startswith("demo"):
        models["card"].label = "Demo model (synthetic data)"
    repo = os.environ.get("HF_REPO_ID_BITCOIN", "").strip() or DEFAULT_HF_REPO_BITCOIN
    if repo.lower() not in {"demo", "none"}:
        lm = _from_hub(repo)
        if lm is not None:
            lm.label = MODEL_LABELS["bitcoin"]
            models["bitcoin"] = lm
    return models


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
        lm = _from_hub(repo)
        if lm is not None:
            return lm
        print("Using the demo model.")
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


def explain(lm: LoadedModel, x: torch.Tensor, top: int = 3) -> list[tuple[str, float, float]]:
    """Features that pushed this score most: gradient x input on the fraud logit.

    Returns ``(name, input value, contribution)`` for the ``top`` largest contributions;
    a positive contribution raised the fraud score. Inputs are standardised, so a value
    reads as "standard deviations from the average transaction".
    """
    x = x.detach().clone().requires_grad_(True)
    logit = lm.model(x).sum()
    (grad,) = torch.autograd.grad(logit, x)
    contrib = (grad * x)[0].detach()
    names = lm.feature_names or default_feature_names(x.shape[1])
    order = torch.argsort(contrib.abs(), descending=True)[:top].tolist()
    return [(names[i] if i < len(names) else f"x{i + 1}", float(x[0, i].detach()), float(contrib[i])) for i in order]


#: Headline of a verdict for each risk level; the chat API reads the level back from it.
RISK_HEADLINES = {"high": "🚨 **High risk**", "elevated": "⚠️ **Elevated risk**", "low": "✅ **Low risk**"}


def verdict(lm: LoadedModel, x: torch.Tensor, label: str = "") -> str:
    with torch.no_grad():
        q = lm.model.quantum_features(x)[0]
        p = float(torch.sigmoid(lm.model.head(q.unsqueeze(0))).squeeze())
    unit = "" if "pca_components" in lm.prep else "σ"  # raw inputs are standardised
    drivers = "; ".join(f"`{n}` = {v:+.1f}{unit} ({'↑' if c > 0 else '↓'} risk)" for n, v, c in explain(lm, x))
    risk = lm.risk(p)
    share = lm.risk_levels.get(risk, {}).get("share")
    place = f"Only {share:.1%} of past transactions scored this high.\n\n" if share else ""
    zs = ", ".join(f"{v:+.2f}" for v in q.tolist())
    head = f"{label}\n\n" if label else ""
    return (f"{head}{RISK_HEADLINES[risk]}: fraud probability **{p:.1%}**\n\n{place}"
            f"Main drivers: {drivers}\n\n"
            f"Quantum readout ⟨Z⟩ per qubit: `{zs}`")


def info(lm: LoadedModel) -> str:
    c = lm.model.cfg
    test = lm.metrics.get("test", {}) if isinstance(lm.metrics, dict) else {}
    def f(k: str) -> str:
        v = test.get(k)
        return f"{v:.4f}" if isinstance(v, float) else "n/a"
    return (f"**QuantumWallop: {lm.label}** · {c.n_qubits} qubits · {c.n_layers} layers · `{c.entangler}` entangler\n\n"
            f"Simulator: `{c.device}` · Weights: {lm.source}\n\n"
            f"Test ROC-AUC {f('roc_auc')} · PR-AUC {f('pr_auc')}"
            + "".join(f"\n\nReviewing the riskiest {r} of transactions catches **{v:.0%}** of fraud"
                      for r, v in list((test.get("fraud_caught_at_alert_rate") or {}).items())[1:2]))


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
        if not all(math.isfinite(v) and abs(v) < 1e30 for v in nums):
            return "Couldn't score that: every value must be an ordinary number (no inf / nan / 1e999)."
        try:
            return verdict(lm, preprocess(lm, nums), f"Your transaction ({len(nums)} values)")
        except ValueError as exc:
            return f"Couldn't score that: {exc}."
    return "I didn't catch that.\n\n" + HELP.format(n=lm.n_inputs)


USE_RE = re.compile(r"^(?:use|switch(?: to)?|model)\s+(card|credit|creditcard|credit-card|bitcoin|btc|crypto|elliptic)\b")


def respond_in_room(models: dict[str, LoadedModel], rooms: RoomStore, room: str, text: str) -> str:
    """Reply in a room: handles model switching, then hands the message to that room's model."""
    t = (text or "").strip().lower()
    m = USE_RE.match(t)
    if m:
        key = "card" if m.group(1).startswith(("card", "credit")) else "bitcoin"
        if key not in models:
            return "The Bitcoin model isn't loaded on this server, so I'm staying on credit cards."
        rooms.set_model(room, key)
        return f"Switched to **{models[key].label}**.\n\n" + info(models[key])
    if t in {"models", "use"}:
        current = rooms.get_model(room)
        return "\n".join(f"- `use {k}`: {lm.label}{' (current)' if k == current else ''}"
                         for k, lm in models.items())
    key = rooms.get_model(room)
    reply = respond(models.get(key, models["card"]), text)
    if "bitcoin" not in models:  # don't advertise a model this server couldn't load
        reply = "\n".join(line for line in reply.split("\n") if not line.startswith("- `use card`"))
    return reply
