"""Hybrid quantum-classical neural network for fraud detection, written in CUDA-Q + PyTorch.

A self-contained example from QuantumWallop (https://github.com/eren1907sngr-blip/QuantumWallop):

    features --Linear--> tanh * pi/2 --RY angle embedding--> variational circuit --<Z_i>--> Linear --> fraud logit

The circuit runs as a native CUDA-Q kernel. Gradients use the parameter-shift rule, and
every shifted circuit of a mini-batch is sent to ``cudaq.observe`` in one broadcast call,
so the GPU simulator sees large batches. The data is a synthetic, heavily imbalanced
"transactions" table (about 3% fraud), so the example needs no downloads. Results are
reported next to a logistic-regression baseline, with ROC-AUC and PR-AUC (accuracy means
little when fraud is rare).

    python cudaq_fraud_qnn.py                  # GPU if available ("nvidia" target), else CPU
    python cudaq_fraud_qnn.py --target qpp-cpu --qubits 4 --layers 2 --epochs 5

Requires: cudaq, torch, scikit-learn. Research example, not financial advice.
"""

# ruff: noqa: F821  (ry, rz, x are CUDA-Q kernel built-ins, resolved by @cudaq.kernel)

from __future__ import annotations

import argparse
import time

import cudaq
import numpy as np
import torch
from cudaq import spin
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn


@cudaq.kernel
def vqc(n_qubits: int, n_layers: int, params: list[float]):
    """RY angle embedding of ``n_qubits`` features, then ``n_layers`` of RZ-RY-RZ + CNOT ring.

    ``params`` = the encoded features (first ``n_qubits`` values) followed by the
    ``3 * n_qubits * n_layers`` trainable circuit weights.
    """
    q = cudaq.qvector(n_qubits)
    for i in range(n_qubits):
        ry(params[i], q[i])
    for layer in range(n_layers):
        for i in range(n_qubits):
            base = n_qubits + 3 * (layer * n_qubits + i)
            rz(params[base], q[i])
            ry(params[base + 1], q[i])
            rz(params[base + 2], q[i])
        for i in range(n_qubits):
            x.ctrl(q[i], q[(i + 1) % n_qubits])


def expectations(param_rows: np.ndarray, n_qubits: int, n_layers: int) -> np.ndarray:
    """<Z_i> for every row of circuit parameters, as one broadcast ``cudaq.observe`` call.

    Returns an array of shape ``(rows, n_qubits)``.
    """
    rows = [list(map(float, r)) for r in param_rows]
    ops = [spin.z(i) for i in range(n_qubits)]
    results = cudaq.observe(vqc, ops, [n_qubits] * len(rows), [n_layers] * len(rows), rows)
    return np.array([[res.expectation() for res in per_row] for per_row in results])


class QuantumFunction(torch.autograd.Function):
    """Forward pass on CUDA-Q; backward pass with the exact parameter-shift rule."""

    @staticmethod
    def forward(ctx, feats: torch.Tensor, weights: torch.Tensor, n_qubits: int, n_layers: int):
        params = torch.cat([feats, weights.expand(len(feats), -1)], dim=1).detach().double().numpy()
        ctx.save_for_backward(torch.from_numpy(params))
        ctx.n_qubits, ctx.n_layers = n_qubits, n_layers
        return torch.from_numpy(expectations(params, n_qubits, n_layers)).to(feats.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (params,) = ctx.saved_tensors
        params = params.numpy()
        batch, n_params = params.shape
        shift = np.pi / 2
        # Every (sample, parameter, +/- shift) circuit, simulated in one batch.
        eye = np.eye(n_params) * shift
        plus = (params[:, None, :] + eye[None]).reshape(-1, n_params)
        minus = (params[:, None, :] - eye[None]).reshape(-1, n_params)
        e = expectations(np.concatenate([plus, minus]), ctx.n_qubits, ctx.n_layers)
        half = batch * n_params
        jac = ((e[:half] - e[half:]) / 2).reshape(batch, n_params, ctx.n_qubits)  # d<Z>/d param
        grad = np.einsum("bpq,bq->bp", jac, grad_out.detach().double().numpy())
        g_feats = torch.from_numpy(grad[:, :ctx.n_qubits]).float()
        g_weights = torch.from_numpy(grad[:, ctx.n_qubits:].sum(axis=0)).float()
        return g_feats, g_weights, None, None


class HybridQNN(nn.Module):
    """Classical encoder -> CUDA-Q variational circuit -> classical head (one fraud logit)."""

    def __init__(self, in_features: int, n_qubits: int, n_layers: int) -> None:
        super().__init__()
        self.n_qubits, self.n_layers = n_qubits, n_layers
        self.encoder = nn.Linear(in_features, n_qubits)
        self.weights = nn.Parameter(torch.rand(3 * n_qubits * n_layers) * 2 * np.pi)
        self.head = nn.Linear(n_qubits, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = torch.tanh(self.encoder(x)) * np.pi / 2
        z = QuantumFunction.apply(angles, self.weights, self.n_qubits, self.n_layers)
        return self.head(z).squeeze(-1)


def make_data(n_samples: int, seed: int):
    """Synthetic imbalanced transactions (about 3% fraud), standardised, stratified split."""
    X, y = make_classification(n_samples=n_samples, n_features=20, n_informative=8, n_redundant=4,
                               weights=[0.97], flip_y=0.01, class_sep=1.2, random_state=seed)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    scaler = StandardScaler().fit(X_tr)
    return scaler.transform(X_tr), scaler.transform(X_te), y_tr, y_te


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--target", default="nvidia", help="CUDA-Q target: nvidia (GPU) or qpp-cpu")
    p.add_argument("--qubits", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    try:
        cudaq.set_target(args.target)
    except Exception:
        print(f"Target '{args.target}' unavailable, falling back to qpp-cpu.")
        cudaq.set_target("qpp-cpu")
    print(f"CUDA-Q target: {cudaq.get_target().name}")

    torch.manual_seed(args.seed)
    X_tr, X_te, y_tr, y_te = make_data(args.samples, args.seed)
    print(f"train={len(y_tr)} test={len(y_te)} fraud rate={y_tr.mean():.3f}")

    model = HybridQNN(X_tr.shape[1], args.qubits, args.layers)
    pos_weight = torch.tensor((1 - y_tr.mean()) / y_tr.mean()) ** 0.5  # soften the class imbalance
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    Xt, yt = torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32)
    Xe = torch.tensor(X_te, dtype=torch.float32)

    for epoch in range(1, args.epochs + 1):
        t0, perm, total = time.time(), torch.randperm(len(yt)), 0.0
        model.train()
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            scores = torch.sigmoid(model(Xe)).numpy()
        print(f"epoch {epoch}: loss {total / len(yt):.4f}  test ROC-AUC {roc_auc_score(y_te, scores):.3f}"
              f"  PR-AUC {average_precision_score(y_te, scores):.3f}  ({time.time() - t0:.1f}s)")

    lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_tr, y_tr)
    lr_scores = lr.predict_proba(X_te)[:, 1]
    print(f"\nHybrid QNN ({args.qubits} qubits): ROC-AUC {roc_auc_score(y_te, scores):.3f}"
          f"  PR-AUC {average_precision_score(y_te, scores):.3f}")
    print(f"Logistic regression:      ROC-AUC {roc_auc_score(y_te, lr_scores):.3f}"
          f"  PR-AUC {average_precision_score(y_te, lr_scores):.3f}")
    print(f"(random-guess PR-AUC = fraud rate = {y_te.mean():.3f})")


if __name__ == "__main__":
    main()
