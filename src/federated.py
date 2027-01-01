"""Building blocks for federated training: several banks, one model, no pooled raw data.

Used by ``examples/federated-banks`` (NVIDIA FLARE). Each bank keeps its own rows, its own
scaler and its own train / validation / test split; only model weights and a validation
score leave a bank. This module has no NVFLARE dependency, so it can be tested without it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

from .data import DataBundle, load_raw, make_loader, preprocess
from .model import HybridQNN, ModelConfig
from .train import evaluate


class FederatedQNN(HybridQNN):
    """``HybridQNN`` built from plain keyword arguments, so a job config can describe it as JSON."""

    def __init__(self, **model_args: Any) -> None:
        super().__init__(ModelConfig(**model_args))


def split_banks(X: pd.DataFrame, y: pd.Series, small_bank_share: float, max_samples: int,
                seed: int) -> list[tuple[pd.DataFrame, pd.Series]]:
    """Deal the rows to a large and a small bank (no row in both, same fraud rate)."""
    if not 0 < small_bank_share <= 0.5:
        raise ValueError("small_bank_share must be above 0 and at most 0.5")
    rows = np.arange(len(y))
    if max_samples and len(rows) > max_samples:
        rows, _ = train_test_split(rows, train_size=max_samples, stratify=y, random_state=seed)
    large, small = train_test_split(rows, test_size=small_bank_share, stratify=y.iloc[rows], random_state=seed)
    return [(X.iloc[part].reset_index(drop=True), y.iloc[part].reset_index(drop=True)) for part in (large, small)]


def load_banks(data_cfg: dict[str, Any], small_bank_share: float, seed: int) -> list[DataBundle]:
    """Load the dataset and prepare each bank's rows using that bank's rows only.

    PCA is off: fitting it would need pooled data. The model's linear encoder compresses instead.
    """
    X, y = load_raw(data_cfg, seed=seed)
    return [preprocess(X_bank, y_bank, n_qubits=0, reduction="none", seed=seed,
                       split=data_cfg["split"], time_column=data_cfg["time_column"],
                       temporal_cutoff=int(data_cfg["temporal_cutoff"]),
                       test_size=float(data_cfg["test_size"]), val_size=float(data_cfg["val_size"]))
            for X_bank, y_bank in split_banks(X, y, small_bank_share, int(data_cfg["max_samples"]), seed)]


class Trainer:
    """The training state that stays at one bank between rounds (data loader, loss, optimizer)."""

    def __init__(self, model: nn.Module, banks: list[DataBundle], train_cfg: dict[str, Any]) -> None:
        batch_size = int(train_cfg["batch_size"])
        loaders = [make_loader(b.X_train, b.y_train, batch_size, shuffle=True) for b in banks]
        self.loader = loaders[0] if len(banks) == 1 else DataLoader(
            ConcatDataset([loader.dataset for loader in loaders]), batch_size=batch_size, shuffle=True)
        labels = np.concatenate([b.y_train for b in banks])
        positives = max(float(labels.sum()), 1.0)
        weight = ((len(labels) - positives) / positives) ** float(train_cfg["pos_weight_exponent"])
        self.model = model
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, dtype=torch.float32))
        self.optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["lr"]))

    def train_epoch(self) -> int:
        """Train on every row once; return the number of optimizer steps (the FedAvg weight)."""
        self.model.train()
        steps = 0
        for xb, yb in self.loader:
            self.optimizer.zero_grad()
            self.loss_fn(self.model(xb), yb).backward()
            self.optimizer.step()
            steps += 1
        return steps


def validation_pr_auc(model: nn.Module, bank: DataBundle) -> float:
    """PR-AUC on a bank's own validation rows."""
    score = evaluate(model, make_loader(bank.X_val, bank.y_val, 1024, shuffle=False), nn.BCEWithLogitsLoss())["pr_auc"]
    if np.isnan(score):
        raise ValueError("a bank's validation rows need both fraud and normal transactions; use more rows")
    return score


def score_on_test(model: nn.Module, bank: DataBundle) -> dict[str, Any]:
    """ROC-AUC, PR-AUC and fraud caught at fixed alert rates on a bank's own test rows."""
    loader = make_loader(bank.X_test, bank.y_test, 1024, shuffle=False)
    return evaluate(model, loader, nn.BCEWithLogitsLoss(), business=True)
