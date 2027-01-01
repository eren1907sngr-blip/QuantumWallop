"""NVIDIA CUDA-Q implementation of the QuantumWallop variational circuit.

The same VQC as ``src/model.py`` (angle embedding, strong or basic entangling layers, optional
data re-uploading, Pauli-Z readout; the tests compare it with PennyLane), written as a native CUDA-Q kernel so it runs on NVIDIA's own stack::

    cudaq.set_target("nvidia")     # GPU statevector (cuStateVec)
    cudaq.set_target("qpp-cpu")    # CPU fallback

It plugs into PyTorch through a custom ``autograd.Function`` that uses the exact
parameter-shift rule, so gradients flow to both the circuit weights and the classical
encoder. Install with ``pip install cudaq`` (Linux x86_64 / aarch64; GPU needs CUDA 12+).
"""

# ruff: noqa: F821  (rx, ry, rz, x are CUDA-Q kernel built-ins, resolved by @cudaq.kernel)

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

try:
    import cudaq
except ImportError:  # pragma: no cover - optional dependency
    cudaq = None


if cudaq is not None:

    @cudaq.kernel
    def vqc_kernel(feats: list[float], weights: list[float], reaches: list[int], n_qubits: int, strong: bool):
        """One pass per entry of ``reaches``: RY embedding (while angles last), rotations, CNOTs.

        ``feats`` holds ``n_qubits`` angles, or ``n_qubits`` per layer for data re-uploading.
        ``reaches[layer]`` is the distance between control and target in that layer's CNOT ring.
        """
        q = cudaq.qvector(n_qubits)
        n_layers = len(reaches)
        for layer in range(n_layers):
            if layer * n_qubits < len(feats):
                for i in range(n_qubits):
                    ry(feats[layer * n_qubits + i], q[i])
            for i in range(n_qubits):
                if strong:
                    base = (layer * n_qubits + i) * 3
                    rz(weights[base], q[i])
                    ry(weights[base + 1], q[i])
                    rz(weights[base + 2], q[i])
                else:
                    rx(weights[layer * n_qubits + i], q[i])
            n_cnots = n_qubits
            if n_qubits == 1:
                n_cnots = 0
            if n_qubits == 2 and not strong:
                n_cnots = 1
            for i in range(n_cnots):
                x.ctrl(q[i], q[(i + reaches[layer]) % n_qubits])


def cnot_reaches(n_qubits: int, n_layers: int, strong: bool, reupload: bool) -> list[int]:
    """Control-to-target distance per layer, as in PennyLane: only plain strong layers widen it."""
    if strong and not reupload and n_qubits > 1:
        return [layer % (n_qubits - 1) + 1 for layer in range(n_layers)]
    return [1] * n_layers


def set_target(target: str) -> str:
    """Select the CUDA-Q simulator: ``"nvidia"`` (GPU) or ``"qpp-cpu"``. Falls back to CPU."""
    if cudaq is None:
        raise ImportError("CUDA-Q is not installed: `pip install cudaq`")
    try:
        cudaq.set_target(target)
    except Exception:
        if target == "nvidia":
            print("CUDA-Q 'nvidia' target unavailable (no GPU?); using 'qpp-cpu'.")
            cudaq.set_target("qpp-cpu")
        else:
            raise
    return cudaq.get_target().name


@dataclass(frozen=True)
class _Circuit:
    """The fixed part of the circuit: everything except the angles."""

    n_qubits: int
    reaches: tuple[int, ...]
    strong: bool
    reupload: bool

    def expectations(self, feats: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Simulate once and read every <Z_i> from the statevector probabilities."""
        state = np.asarray(cudaq.get_state(vqc_kernel, feats.tolist(), weights.tolist(), list(self.reaches),
                                           self.n_qubits, self.strong))
        probs = np.abs(state) ** 2
        idx = np.arange(len(probs))
        # CUDA-Q orders basis states little-endian: qubit i is bit i of the index.
        return np.array([probs @ (1 - 2 * ((idx >> i) & 1)) for i in range(self.n_qubits)])

    def embed_angles(self, x: np.ndarray) -> np.ndarray:
        """The RY angles in gate order: the features once, or once per layer with re-uploading."""
        return np.tile(x, len(self.reaches)) if self.reupload else x.copy()

    def shift_gradient(self, feats: np.ndarray, weights: np.ndarray, grad_out: np.ndarray) -> np.ndarray:
        """Parameter-shift gradient for every gate angle (embedding angles first, then weights)."""
        angles, n_feats = np.concatenate([feats, weights]), len(feats)
        grad = np.zeros_like(angles)
        for j in range(len(angles)):
            plus, minus = angles.copy(), angles.copy()
            plus[j] += math.pi / 2
            minus[j] -= math.pi / 2
            diff = (self.expectations(plus[:n_feats], plus[n_feats:])
                    - self.expectations(minus[:n_feats], minus[n_feats:])) / 2
            grad[j] = grad_out @ diff
        return grad


class _CudaqFunction(torch.autograd.Function):
    """Forward on CUDA-Q; backward with the parameter-shift rule (exact for RX/RY/RZ)."""

    @staticmethod
    def forward(ctx, inputs: torch.Tensor, weights: torch.Tensor, circuit: _Circuit):
        x_np = inputs.detach().cpu().double().numpy()
        w_np = weights.detach().cpu().double().numpy().ravel()
        out = np.stack([circuit.expectations(circuit.embed_angles(x), w_np) for x in x_np])
        ctx.save_for_backward(inputs, weights)
        ctx.circuit = circuit
        return torch.from_numpy(out).to(inputs)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        inputs, weights = ctx.saved_tensors
        circuit = ctx.circuit
        x_np = inputs.detach().cpu().double().numpy()
        w_np = weights.detach().cpu().double().numpy().ravel()
        g = grad_out.detach().cpu().double().numpy()
        grad_x, grad_w = np.zeros_like(x_np), np.zeros_like(w_np)
        for b, x in enumerate(x_np):
            feats = circuit.embed_angles(x)
            grad = circuit.shift_gradient(feats, w_np, g[b])
            # A re-uploaded feature drives one gate per layer; its gradient is the sum over them.
            grad_x[b] = grad[:len(feats)].reshape(-1, len(x)).sum(axis=0)
            grad_w += grad[len(feats):]
        return (torch.from_numpy(grad_x).to(inputs),
                torch.from_numpy(grad_w).reshape(weights.shape).to(weights), None)


class CudaqLayer(nn.Module):
    """Drop-in replacement for the PennyLane ``TorchLayer``: (batch, n_qubits) -> (batch, n_qubits).

    Same circuit, same weight shape: a checkpoint trained on any PennyLane device runs here unchanged.
    """

    def __init__(self, n_qubits: int, n_layers: int, target: str = "nvidia", entangler: str = "strong",
                 reupload: bool = False) -> None:
        super().__init__()
        if entangler not in ("strong", "basic"):
            raise ValueError(f"Unknown entangler: {entangler!r}")
        strong = entangler == "strong"
        self.n_qubits, self.n_layers = n_qubits, n_layers
        self.target = set_target(target)
        self.circuit = _Circuit(n_qubits, tuple(cnot_reaches(n_qubits, n_layers, strong, reupload)), strong, reupload)
        shape = (n_layers, n_qubits, 3) if strong else (n_layers, n_qubits)
        self.weights = nn.Parameter(torch.rand(shape) * 2 * math.pi)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return _CudaqFunction.apply(inputs, self.weights, self.circuit)
