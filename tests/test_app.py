"""Chat app logic: model loading from a checkpoint, replies, and shared rooms."""

from __future__ import annotations

import pytest

from src.app_core import RoomStore, _from_checkpoint, respond


@pytest.fixture(scope="module")
def lm(tmp_path_factory):
    from src.train import train

    out = tmp_path_factory.mktemp("ckpt")
    train({
        "data": {"source": "synthetic", "max_samples": 800, "test_size": 0.25, "val_size": 0.2,
                 "reduction": "pca", "label_column": "Class"},
        "model": {"n_qubits": 4, "n_layers": 1, "entangler": "strong", "diff_method": "auto",
                  "device": "default.qubit"},
        "train": {"epochs": 1, "batch_size": 64, "lr": 0.02, "seed": 0, "output_dir": str(out)},
    })
    return _from_checkpoint(out / "model.pt", "test")


def test_replies(lm) -> None:
    assert "example fraud" in respond(lm, "help")
    assert "fraud probability" in respond(lm, "example fraud")
    assert "fraud probability" in respond(lm, "example normal")
    assert "fraud probability" in respond(lm, "random")
    assert "fraud probability" in respond(lm, "0.1, -0.5, 1.2, 0.3")          # reduced features
    assert "fraud probability" in respond(lm, ", ".join(["0.5"] * lm.n_raw))  # raw columns
    assert "Couldn't score" in respond(lm, "1, 2, 3")
    assert "qubits" in respond(lm, "info")
    assert "```" in respond(lm, "circuit")


def test_rooms_shared() -> None:
    store = RoomStore()
    store.append("Eren", "user", "hi")          # phone
    assert store.get("eren")[0]["content"] == "hi"  # laptop sees it (case-insensitive room)
    store.clear("EREN")
    assert store.get("eren") == []
