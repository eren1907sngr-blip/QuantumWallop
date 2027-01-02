"""Adam in a few lines, for servers with little memory.

The first ``torch.optim`` optimizer in a process makes PyTorch import its compiler and SymPy: about 75 MB and
several seconds of CPU time, for code that is never used here. On the 512 MB demo server that was enough to run
out of memory. This does the same arithmetic as ``torch.optim.Adam`` with its default settings
(``test_adam_matches_torch``).
"""

from __future__ import annotations

from collections.abc import Iterable

import torch


class Adam:
    """``torch.optim.Adam(params, lr)`` without weight decay or parameter groups."""

    def __init__(self, params: Iterable[torch.Tensor], lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.lr, self.betas, self.eps = lr, betas, eps
        self.steps = 0
        self.mean = [torch.zeros_like(p) for p in self.params]
        self.square = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self) -> None:
        """Forget the gradients of the last step."""
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self) -> None:
        """Move every parameter that has a gradient."""
        self.steps += 1
        b1, b2 = self.betas
        rate = self.lr / (1 - b1**self.steps)
        root = (1 - b2**self.steps) ** 0.5
        for p, m, v in zip(self.params, self.mean, self.square, strict=True):
            if p.grad is None:
                continue
            m.lerp_(p.grad, 1 - b1)
            v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
            p.addcdiv_(m, (v.sqrt() / root).add_(self.eps), value=-rate)
