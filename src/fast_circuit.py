"""The hybrid model's circuit simulated directly in PyTorch, for fast training on small CPUs.

PennyLane spends most of each training step preparing the circuit, not computing it. For the default setup
(``default.qubit``, strongly entangling layers, exact gradients) the same state vector can be computed with a few
tensor operations per gate. ``FastTorchLayer`` is still a PennyLane ``TorchLayer``: same weights, checkpoints and
circuit drawing; only ``forward`` differs. The tests compare values and gradients with PennyLane.
"""

from __future__ import annotations

import pennylane as qml
import torch


def cnot_ring(n_qubits: int, reach: int) -> torch.Tensor:
    """Index map of the CNOTs ``i -> i + reach`` for every qubit in turn (qubit 0 is the leftmost bit)."""
    index = torch.arange(2 ** n_qubits)
    for control in reversed(range(n_qubits)):  # new[k] = old[index[k]], so the last gate is looked up first
        target = (control + reach) % n_qubits
        flip = (index >> (n_qubits - 1 - control)) & 1
        index = index ^ (flip << (n_qubits - 1 - target))
    return index


def _embed(state: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """RY(angles[:, q]) on every qubit q; ``state`` has shape ``(batch, 2**n)``."""
    batch, n = angles.shape
    cos, sin = torch.cos(angles / 2), torch.sin(angles / 2)
    for q in range(n):
        a, b = state.reshape(batch, 2 ** q, 2, -1).unbind(2)
        c, s = cos[:, q, None, None], sin[:, q, None, None]
        state = torch.stack((c * a - s * b, s * a + c * b), dim=2)
    return state.reshape(batch, -1)


def _rotate(state: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi) on every qubit; ``weights`` is ``(n, 3)``."""
    phi, theta, omega = weights.unbind(1)
    cos, sin = torch.cos(theta / 2), torch.sin(theta / 2)
    plus, minus = (phi + omega) / 2, (phi - omega) / 2
    one = torch.ones_like(plus)  # not torch.polar(cos, ...): its gradient is wrong for a negative magnitude
    e_plus, e_minus = torch.polar(one, plus), torch.polar(one, minus)
    gates = torch.stack((cos * e_plus.conj(), -sin * e_minus, sin * e_minus.conj(), cos * e_plus),
                        dim=1).reshape(-1, 2, 2)
    for first in range(0, len(gates), 4):  # one matrix for up to four qubits: fewer, larger steps are faster
        block = gates[first]
        for gate in gates[first + 1:first + 4]:
            block = torch.einsum("ab,cd->acbd", block, gate).reshape(2 * len(block), -1)
        batch, size = len(state), len(block)
        if size == state.shape[1]:
            return state @ block.T
        state = torch.einsum("ij,bljr->blir", block, state.reshape(batch, 2 ** first, size, -1)).reshape(batch, -1)
    return state


class FastTorchLayer(qml.qnn.TorchLayer):
    """A ``TorchLayer`` whose forward pass runs the circuit of ``build_qlayer`` in plain PyTorch."""

    def __init__(self, qnode: qml.QNode, weight_shapes: dict, reupload: bool) -> None:
        super().__init__(qnode, weight_shapes)
        self.reupload = reupload
        n_layers, n, _ = weight_shapes["weights"]
        bits = torch.arange(2 ** n)[:, None] >> torch.arange(n - 1, -1, -1)
        self.register_buffer("_signs", 1.0 - 2.0 * (bits & 1).double(), persistent=False)
        # PennyLane widens the CNOT reach layer by layer; re-uploading applies one-layer blocks, so it stays 1
        rings = [cnot_ring(n, 1 if reupload else layer % (n - 1) + 1) if n > 1 else torch.arange(2)
                 for layer in range(n_layers)]
        self.register_buffer("_rings", torch.stack(rings), persistent=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Pauli-Z expectation of each qubit, same shape as ``inputs``."""
        angles, weights = inputs.reshape(-1, inputs.shape[-1]).double(), self.weights.double()
        state = torch.zeros(len(angles), len(self._signs), dtype=torch.complex128, device=angles.device)
        state[:, 0] = 1
        for layer, ring in enumerate(self._rings):
            if layer == 0 or self.reupload:
                state = _embed(state, angles)
            state = _rotate(state, weights[layer])[:, ring]
        probabilities = state.real ** 2 + state.imag ** 2
        return (probabilities @ self._signs).reshape(inputs.shape).to(inputs.dtype)
