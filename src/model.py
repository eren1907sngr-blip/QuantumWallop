"""Hybrid quantum-classical model: classical encoder -> VQC -> classical head.

::

    x (in_features) --Linear--> tanh * pi/2 --AngleEmbedding--> [VQC] --<Z_i>--> Linear --> logit

The variational quantum circuit (VQC) is simulated with a configurable PennyLane device
(``default.qubit`` on CPU by default, ``lightning.qubit`` for fast C++ CPU simulation, or
``lightning.gpu`` for NVIDIA cuStateVec on a CUDA GPU) and wrapped as a ``torch.nn.Module`` via ``qml.qnn.TorchLayer`` so gradients flow
end-to-end through classical and quantum parameters. The default setup runs in ``src/fast_circuit.py``, which gives the
same numbers as PennyLane in less time.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import pennylane as qml
import torch
from torch import nn

from .fast_circuit import FastTorchLayer


@dataclass
class ModelConfig:
    """Hyper-parameters needed to rebuild the model (saved next to the weights)."""

    in_features: int
    n_qubits: int = 4
    n_layers: int = 2
    entangler: str = "strong"  # "strong" | "basic"
    diff_method: str = "auto"  # "auto" picks backprop on default.qubit, adjoint on lightning.*
    device: str = "default.qubit"  # default.qubit | lightning.qubit | lightning.gpu | cudaq.nvidia | cudaq.cpu
    reupload: bool = False  # data re-uploading: re-encode the features before every variational layer

    def to_dict(self) -> dict:
        return asdict(self)


SUPPORTED_DEVICES = ("default.qubit", "lightning.qubit", "lightning.gpu", "cudaq.nvidia", "cudaq.cpu")


def resolve_diff_method(device: str, diff_method: str) -> str:
    """Pick a gradient method that the device supports.

    ``default.qubit`` is differentiable end-to-end with ``backprop``; the Lightning
    simulators (C++ / cuStateVec) use the memory-efficient ``adjoint`` method instead.
    """
    if diff_method != "auto":
        if device != "default.qubit" and diff_method == "backprop":
            return "adjoint"
        return diff_method
    return "backprop" if device == "default.qubit" else "adjoint"


def make_device(device: str, n_qubits: int) -> qml.devices.Device:
    """Create the simulator, with a clear error if the GPU plugin is missing."""
    if device not in SUPPORTED_DEVICES:
        raise ValueError(f"Unknown device {device!r}; choose one of {SUPPORTED_DEVICES}")
    try:
        return qml.device(device, wires=n_qubits)
    except Exception as exc:  # plugin not installed / no CUDA device
        if device == "lightning.gpu":
            raise RuntimeError(
                "lightning.gpu needs an NVIDIA GPU and `pip install pennylane-lightning-gpu "
                "custatevec-cu12`. In Colab: Runtime > Change runtime type > GPU."
            ) from exc
        raise


def build_qlayer(n_qubits: int, n_layers: int, entangler: str = "strong",
                 diff_method: str = "auto", device: str = "default.qubit", reupload: bool = False) -> nn.Module:
    """Create the VQC as a ``TorchLayer`` returning ``n_qubits`` Pauli-Z expectations.

    With ``reupload=True`` the features are embedded again before each variational layer
    (data re-uploading), which makes the circuit a richer function of its inputs for the
    same qubit count. ``device="cudaq.nvidia"`` / ``"cudaq.cpu"`` returns the native NVIDIA
    CUDA-Q layer (see ``src/cudaq_layer.py``) instead of a PennyLane one.
    """
    if device.startswith("cudaq."):
        if reupload:
            raise ValueError("reupload is not implemented for the CUDA-Q layer yet; use a PennyLane device")
        from .cudaq_layer import CudaqLayer

        return CudaqLayer(n_qubits, n_layers, target="nvidia" if device == "cudaq.nvidia" else "qpp-cpu")
    dev = make_device(device, n_qubits)
    diff_method = resolve_diff_method(device, diff_method)

    if entangler == "strong":
        weight_shape = qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_qubits)
    elif entangler == "basic":
        weight_shape = (n_layers, n_qubits)
    else:
        raise ValueError(f"Unknown entangler: {entangler!r}")

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(inputs: torch.Tensor, weights: torch.Tensor) -> list:
        layers = qml.StronglyEntanglingLayers if entangler == "strong" else qml.BasicEntanglerLayers
        if reupload:
            for layer in range(n_layers):
                qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
                layers(weights[layer:layer + 1], wires=range(n_qubits))
        else:
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            layers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

    if device == "default.qubit" and diff_method == "backprop" and entangler == "strong":
        return FastTorchLayer(circuit, {"weights": weight_shape}, reupload)  # same results, much faster
    return qml.qnn.TorchLayer(circuit, {"weights": weight_shape})


class HybridQNN(nn.Module):
    """Classical encoder + variational quantum circuit + classical classification head."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Linear(cfg.in_features, cfg.n_qubits)
        self.qlayer = build_qlayer(cfg.n_qubits, cfg.n_layers, cfg.entangler,
                                   cfg.diff_method, cfg.device, cfg.reupload)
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
