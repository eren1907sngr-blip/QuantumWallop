"""Ranking new transactions with models trained on the caller's own history (offline)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import src.api as api_mod
from src.pilot import PilotError, sample_pilot_frame
from src.ranking import RANK_COLUMNS, rank_new


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    df = sample_pilot_frame(n_rows=2500)
    new = df.iloc[2000:].reset_index(drop=True)
    return df.iloc[:2000], new.drop(columns="is_fraud"), new["is_fraud"].to_numpy()


def test_fraud_goes_to_the_top_of_the_list(data) -> None:
    history, new, y = data
    r = rank_new(history, new, epochs=2, ensemble=1)
    assert list(r.table["review_rank"]) == list(range(1, len(new) + 1))
    assert sorted(r.table.index) == list(range(len(new)))
    assert (r.table.sort_index()["transaction_id"] == new["transaction_id"]).all()  # scores stay on their row
    top = y[r.table.index[:50]].mean()
    assert top > 3 * y.mean()
    assert r.n_history == 2000 and not {"transaction_id", "timestamp"} & set(r.features)


def test_messy_new_file(data) -> None:
    history, new, _ = data
    messy = new.rename(columns={"feature_0": " Feature_0 "}).iloc[::-1].reset_index(drop=True)
    messy["feature_1"] = [f"${v:,.4f}" for v in messy["feature_1"]]
    messy.loc[0, "feature_1"] = "n/a"
    messy["review_rank"] = "old"  # re-uploading a previous list replaces its columns
    r = rank_new(history, messy, epochs=1, ensemble=1)
    assert np.isfinite(r.table[list(RANK_COLUMNS)].to_numpy(dtype=float)).all()
    assert any(n.startswith("1 blank") for n in r.notes)
    assert len(rank_new(history, new.head(1), epochs=1, ensemble=1).table) == 1


def test_errors_are_explained(data) -> None:
    history, new, _ = data
    with pytest.raises(PilotError, match="missing columns the history has: feature_2"):
        rank_new(history, new.drop(columns="feature_2"))
    with pytest.raises(PilotError, match="No label column"):
        rank_new(history.drop(columns="is_fraud"), new)
    with pytest.raises(PilotError, match="at least 10 fraud"):
        rank_new(history[history["is_fraud"] == 0], new)
    with pytest.raises(PilotError, match="between 1 and"):
        rank_new(history, new.head(0))


def test_rank_api(data, monkeypatch) -> None:
    history, new, _ = data
    client = TestClient(api_mod.build_api({}))
    body = {"history": history.to_dict("records"), "transactions": new.head(20).to_dict("records")}
    monkeypatch.setattr(api_mod, "rank_new", lambda h, t, *a: rank_new(h, t, *a, epochs=1, ensemble=1))
    out = client.post("/api/rank", json=body).json()
    assert sorted(x["review_rank"] for x in out["results"]) == list(range(1, 21))
    assert set(out["results"][0]) == set(RANK_COLUMNS) and out["trained_on"]["rows"] == 2000
    bad = client.post("/api/rank", json={**body, "label_column": "nope"})
    assert bad.status_code == 422 and "nope" in bad.json()["detail"]
    assert client.post("/api/rank", json=body).status_code == 200  # an error doesn't leave the server "busy"

    def busy(*_):
        assert client.post("/api/rank", json=body).status_code == 503
        raise PilotError("done")

    monkeypatch.setattr(api_mod, "rank_new", busy)
    assert client.post("/api/rank", json=body).status_code == 422
    monkeypatch.setenv("API_KEY", "s3cret")
    assert client.post("/api/rank", json=body).status_code == 401
