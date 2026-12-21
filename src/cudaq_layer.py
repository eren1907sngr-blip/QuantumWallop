"""NVIDIA CUDA-Q implementation of the QuantumWallop variational circuit.

The same VQC as ``src/model.py`` (angle embedding + strongly-entangling-style layers,
Pauli-Z readout), written as a native CUDA-Q kernel so it runs on NVIDIA's own stack::

    cudaq.set_target("nvidia")     # GPU statevector (cuStateVec)
    cudaq.set_target("qpp-cpu")    # CPU fallback

It plugs into PyTorch through a custom ``autograd.Function`` that uses the exact
parameter-shift rule, so gradients flow to both the circuit weights and the classical
encoder. Install with ``pip install cudaq`` (Linux x86_64 / aarch64; GPU needs CUDA 12+).
"""

# ruff: noqa: F821  (ry, rz, x are CUDA-Q kernel built-ins, resolved by @cudaq.kernel)

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

try:
    import cudaq
except ImportError:  # pragma: no cover - optional dependency
    cudaq = None


if cudaq is not None:

    @cudaq.kernel
    def vqc_kernel(feats: list[float], weights: list[float], n_qubits: int, n_layers: int):
        """RY angle embedding, then per layer: RZ-RY-RZ rotations on each qubit + CNOT ring."""
        q = cudaq.qvector(n_qubits)
        for i in range(n_qubits):
            ry(feats[i], q[i])
        for layer in range(n_layers):
            for i in range(n_qubits):
                base = layer * n_qubits * 3 + i * 3
                rz(weights[base], q[i])
                ry(weights[base + 1], q[i])
                rz(weights[base + 2], q[i])
            for i in range(n_qubits):
                x.ctrl(q[i], q[(i + 1) % n_qubits])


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


def _z_expectations(feats: np.ndarray, weights: np.ndarray, n_qubits: int, n_layers: int) -> np.ndarray:
    """Simulate once and read every <Z_i> from the statevector probabilities."""
    state = np.asarray(cudaq.get_state(vqc_kernel, feats.tolist(), weights.tolist(), n_qubits, n_layers))
    probs = np.abs(state) ** 2
    idx = np.arange(len(probs))
    # CUDA-Q orders basis states little-endian: qubit i is bit i of the index.
    return np.array([probs @ (1 - 2 * ((idx >> i) & 1)) for i in range(n_qubits)])


class _CudaqFunction(torch.autograd.Function):
    """Forward on CUDA-Q; backward with the parameter-shift rule (exact for RX/RY/RZ)."""

    @staticmethod
    def forward(ctx, inputs: torch.Tensor, weights: torch.Tensor, n_qubits: int, n_layers: int):
        x_np = inputs.detach().cpu().double().numpy()
        w_np = weights.detach().cpu().double().numpy()
        out = np.stack([_z_expectations(x, w_np, n_qubits, n_layers) for x in x_np])
        ctx.save_for_backward(inputs, weights)
        ctx.n_qubits, ctx.n_layers = n_qubits, n_layers
        return torch.from_numpy(out).to(inputs.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        inputs, weights = ctx.saved_tensors
        nq, nl = ctx.n_qubits, ctx.n_layers
        x_np = inputs.detach().cpu().double().numpy()
        w_np = weights.detach().cpu().double().numpy()
        g = grad_out.detach().cpu().double().numpy()
        shift = math.pi / 2
        grad_x = np.zeros_like(x_np)
        grad_w = np.zeros_like(w_np)
        for b, x in enumerate(x_np):
            for i in range(len(x)):
                xp, xm = x.copy(), x.copy()
                xp[i] += shift
                xm[i] -= shift
                d = (_z_expectations(xp, w_np, nq, nl) - _z_expectations(xm, w_np, nq, nl)) / 2
                grad_x[b, i] = g[b] @ d
            for j in range(len(w_np)):
                wp, wm = w_np.copy(), w_np.copy()
                wp[j] += shift
                wm[j] -= shift
                d = (_z_expectations(x, wp, nq, nl) - _z_expectations(x, wm, nq, nl)) / 2
                grad_w[j] += g[b] @ d
        return (torch.from_numpy(grad_x).to(inputs.dtype),
                torch.from_numpy(grad_w).to(weights.dtype), None, None)


class CudaqLayer(nn.Module):
    """Drop-in replacement for the PennyLane ``TorchLayer``: (batch, n_qubits) -> (batch, n_qubits)."""

    def __init__(self, n_qubits: int, n_layers: int, target: str = "nvidia") -> None:
        super().__init__()
        self.n_qubits, self.n_layers = n_qubits, n_layers
        self.target = set_target(target)
        self.weights = nn.Parameter(torch.rand(n_layers * n_qubits * 3) * 2 * math.pi)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return _CudaqFunction.apply(inputs, self.weights, self.n_qubits, self.n_layers)
