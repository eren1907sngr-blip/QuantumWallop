"""Federated training: bank separation, local training, and the full FLARE job when it is installed."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import load_config
from src.federated import FederatedQNN, Trainer, load_banks, score_on_test, split_banks, validation_pr_auc

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_banks_share_no_rows() -> None:
    X = pd.DataFrame({"id": np.arange(1000)})
    y = pd.Series(np.arange(1000) % 10 == 0).astype(int)
    large, small = split_banks(X, y, small_bank_share=0.2, max_samples=500, seed=0)
    ids_large, ids_small = set(large[0]["id"]), set(small[0]["id"])
    assert (len(ids_large), len(ids_small)) == (400, 100) and not ids_large & ids_small
    assert (large[1].to_numpy() == (large[0]["id"] % 10 == 0)).all()  # labels stay with their rows
    with pytest.raises(ValueError, match="small_bank_share"):
        split_banks(X, y, small_bank_share=0.0, max_samples=0, seed=0)


def test_each_bank_trains_on_its_own_rows() -> None:
    cfg = load_config()
    data_cfg = {**cfg["data"], "source": "synthetic"}
    banks = load_banks(data_cfg, small_bank_share=0.3, seed=0)
    assert not np.allclose(banks[0].scaler.mean_, banks[1].scaler.mean_)  # no shared statistics
    model = FederatedQNN(**{**cfg["model"], "in_features": banks[1].n_features})
    before = model.encoder.weight.detach().clone()
    steps = Trainer(model, [banks[1]], cfg["train"]).train_epoch()
    assert steps == int(np.ceil(len(banks[1].y_train) / cfg["train"]["batch_size"]))
    assert not torch.equal(before, model.encoder.weight)
    assert 0 <= validation_pr_auc(model, banks[1]) <= 1
    assert "fraud_caught_at_alert_rate" in score_on_test(model, banks[1])


def test_flare_job(tmp_path) -> None:
    """The NVIDIA FLARE simulation finishes and reports every way of training for both banks."""
    pytest.importorskip("nvflare")
    subprocess.run([sys.executable, str(ROOT / "examples" / "federated-banks" / "job.py"), "--source", "synthetic",
                    "--epochs", "1", "--output_dir", str(tmp_path)], check=True, timeout=300, cwd=tmp_path)
    results = json.loads((tmp_path / "federated" / "results.json").read_text())["results"]
    assert set(results) == {"large bank", "small bank"}
    assert all({"alone", "federated", "pooled", "boosting, alone"} == set(r) for r in results.values())
