"""Batch scoring core and REST API (no network: synthetic data)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import build_api
from src.app_core import _from_checkpoint
from src.scoring import raw_feature_names, risk_level, score_frame, score_rows


@pytest.fixture(scope="module")
def lm(tmp_path_factory):
    from src.train import train

    out = tmp_path_factory.mktemp("ckpt")
    train({"data": {"source": "synthetic", "max_samples": 600, "test_size": 0.25, "val_size": 0.2,
                    "reduction": "none", "label_column": "Class"},
           "model": {"n_qubits": 3, "n_layers": 1, "entangler": "basic", "diff_method": "auto",
                     "device": "default.qubit"},
           "train": {"epochs": 1, "batch_size": 64, "lr": 0.02, "seed": 0, "output_dir": str(out)}})
    return _from_checkpoint(out / "model.pt", "test")


def test_score_rows(lm) -> None:
    rows = np.random.default_rng(0).normal(size=(7, lm.n_raw))
    res = score_rows(lm, rows)
    assert len(res) == 7
    for r in res:
        assert 0 <= r["fraud_probability"] <= 1 and r["risk"] == risk_level(r["fraud_probability"])
        assert len(r["drivers"]) == 3 and r["drivers"][0]["feature"] in lm.feature_names
    # Batch scores equal one-by-one scores (rows are independent).
    single = score_rows(lm, rows[3])[0]["fraud_probability"]
    assert abs(single - res[3]["fraud_probability"]) < 1e-5
    with pytest.raises(ValueError):
        score_rows(lm, rows[:, :-1])


def test_score_frame(lm) -> None:
    names = raw_feature_names(lm)
    df = pd.DataFrame(np.zeros((4, len(names))), columns=names)
    df.insert(0, "tx_id", ["a", "b", "c", "d"])
    df["Class"] = 0
    out = score_frame(lm, df)
    assert list(out.columns[-3:]) == ["fraud_probability", "risk", "top_drivers"] and out["tx_id"].tolist()[0] == "a"
    # Unnamed numeric columns in order also work; the label column is ignored.
    anon = pd.DataFrame(np.zeros((2, len(names))), columns=[f"c{i}" for i in range(len(names))])
    anon["label"] = 1
    assert len(score_frame(lm, anon)) == 2
    with pytest.raises(ValueError):
        score_frame(lm, anon.iloc[:, :3])


def test_api(lm, monkeypatch) -> None:
    client = TestClient(build_api({"card": lm}))
    assert client.get("/api/health").json()["models"] == ["card"]
    feats = client.get("/api/models").json()["models"]["card"]["features"]
    assert len(feats) == lm.n_raw
    r = client.post("/api/score", json={"transactions": [[0.1] * lm.n_raw, [2.0] * lm.n_raw]})
    assert r.status_code == 200 and len(r.json()["results"]) == 2 and "disclaimer" in r.json()
    r = client.post("/api/score", json={"transactions": [{f: 0.0 for f in feats}]})
    assert r.status_code == 200
    assert client.post("/api/score", json={"transactions": [[1.0, 2.0]]}).status_code == 422
    assert client.post("/api/score", json={"model": "nope", "transactions": [[0.0] * lm.n_raw]}).status_code == 404
    monkeypatch.setenv("API_KEY", "s3cret")
    body = {"transactions": [[0.0] * lm.n_raw]}
    assert client.post("/api/score", json=body).status_code == 401
    assert client.post("/api/score", json=body, headers={"X-API-Key": "s3cret"}).status_code == 200
