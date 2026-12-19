"""Hybrid quantum-classical model: classical encoder -> VQC -> classical head.

::

    x (in_features) --Linear--> tanh * pi/2 --AngleEmbedding--> [VQC] --<Z_i>--> Linear --> logit

The variational quantum circuit (VQC) is simulated with PennyLane's ``default.qubit``
and wrapped as a ``torch.nn.Module`` via ``qml.qnn.TorchLayer`` so gradients flow
end-to-end through classical and quantum parameters.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import pennylane as qml
import torch
from torch import nn


@dataclass
class ModelConfig:
    """Hyper-parameters needed to rebuild the model (saved next to the weights)."""

    in_features: int
    n_qubits: int = 4
    n_layers: int = 2
    entangler: str = "strong"  # "strong" | "basic"
    diff_method: str = "backprop"

    def to_dict(self) -> dict:
        return asdict(self)


def build_qlayer(n_qubits: int, n_layers: int, entangler: str = "strong",
                 diff_method: str = "backprop") -> nn.Module:
    """Create the VQC as a ``TorchLayer`` returning ``n_qubits`` Pauli-Z expectations."""
    dev = qml.device("default.qubit", wires=n_qubits)

    if entangler == "strong":
        weight_shape = qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_qubits)
    elif entangler == "basic":
        weight_shape = (n_layers, n_qubits)
    else:
        raise ValueError(f"Unknown entangler: {entangler!r}")

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(inputs: torch.Tensor, weights: torch.Tensor) -> list:
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        if entangler == "strong":
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        else:
            qml.BasicEntanglerLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

    return qml.qnn.TorchLayer(circuit, {"weights": weight_shape})


class HybridQNN(nn.Module):
    """Classical encoder + variational quantum circuit + classical classification head."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Linear(cfg.in_features, cfg.n_qubits)
        self.qlayer = build_qlayer(cfg.n_qubits, cfg.n_layers, cfg.entangler, cfg.diff_method)
        self.head = nn.Linear(cfg.n_qubits, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Map features to rotation angles in [-pi/2, pi/2]."""
        return torch.tanh(self.encoder(x)) * (math.pi / 2)

    def quantum_features(self, x: torch.Tensor) -> torch.Tensor:
        """Pauli-Z expectation values, shape ``(batch, n_qubits)``, each in [-1, 1]."""
        return self.qlayer(self.encode(x)).float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape ``(batch,)``; apply ``sigmoid`` for probabilities."""
        return self.head(self.quantum_features(x)).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))
