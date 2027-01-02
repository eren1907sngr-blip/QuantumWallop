"""Batch scoring core and REST API (no network: synthetic data)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import build_api, mount_mascot_pet, redirect_mascot, serve_touch_icon
from src.app_core import _from_checkpoint
from src.metrics import risk_cutoffs
from src.scoring import raw_feature_names, score_frame, score_rows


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
        assert 0 <= r["fraud_probability"] <= 1 and r["risk"] == lm.risk(r["fraud_probability"])
        assert len(r["drivers"]) == 3 and r["drivers"][0]["feature"] in lm.feature_names
    # Batch scores equal one-by-one scores (rows are independent).
    single = score_rows(lm, rows[3])[0]["fraud_probability"]
    assert abs(single - res[3]["fraud_probability"]) < 1e-5
    with pytest.raises(ValueError):
        score_rows(lm, rows[:, :-1])


def test_risk_levels_come_from_validation_scores(lm) -> None:
    y = np.zeros(1000, dtype=int)
    y[:4] = 1
    probs = np.linspace(0.3, 0, 1000)  # every score is far below 0.7, the old fixed cut-off
    levels = risk_cutoffs(y, probs)
    assert [(probs >= v["cutoff"]).sum() for v in levels.values()] == [5, 50]  # 0.5% and 5%
    assert levels["high"]["fraud_caught"] == 1
    assert risk_cutoffs(y, 0.6 + probs)["elevated"]["cutoff"] == 0.4  # never stricter than the plain reading
    often = risk_cutoffs(np.arange(1000) % 5 == 0, probs)  # 20% fraud: the shares grow with it
    assert np.isclose(often["high"]["share"], 0.1) and np.isclose(often["elevated"]["share"], 0.3)

    high, elevated = lm.cutoffs
    assert high >= elevated and lm.risk_levels["high"]["cutoff"] == high
    assert [lm.risk(p) for p in (high, elevated, elevated - 1e-6)][1:] == ["elevated" if high > elevated else "high", "low"]
    assert replace(lm, risk_levels={}).cutoffs == (0.7, 0.4)  # models published before this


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


def test_fraud_caught_at_alert_rates() -> None:
    from src.metrics import fraud_caught_at_alert_rates

    y = np.array([1, 0, 0, 0, 1] + [0] * 195)          # 2 frauds in 200
    s = np.array([0.9, 0.8, 0.1, 0.1, 0.05] + [0.0] * 195)
    out = fraud_caught_at_alert_rates(y, s)
    assert out == {"0.5%": 0.5, "1%": 0.5, "5%": 1.0}   # top 1, top 2, top 10 rows


def test_model_card_alert_rates() -> None:
    from src.push_to_hub import render_model_card

    cfg = {"in_features": 30, "n_qubits": 8, "n_layers": 4, "entangler": "strong"}
    metrics = {"test": {"roc_auc": 0.9, "pr_auc": 0.5, "fraud_caught_at_alert_rate": {"0.5%": 0.4, "1%": 0.6, "5%": 0.9}},
               "config": {"data": {"source": "openml", "reduction": "none"}}}
    card = render_model_card("u/r", cfg, metrics,
                             {"xgboost": {"roc_auc": 0.95, "pr_auc": 0.8, "fraud_caught_at_alert_rate": {"0.5%": 0.5, "1%": 0.7, "5%": 0.95}}})
    assert "Top 1%" in card and "| xgboost (classical) | 0.5000 | 0.7000 | 0.9500 |" in card


def test_hardening(lm) -> None:
    """Public-server limits: rooms are capped, long messages cut, NaN metrics stay valid JSON."""
    from src.api import _json_safe
    from src.app_core import MAX_MESSAGE_CHARS, RoomStore

    store = RoomStore(max_rooms=3)
    for name in ["a", "b", "c", "d"]:
        store.append(name, "user", "x" * (MAX_MESSAGE_CHARS + 50))
    assert store.get("a") == [] and len(store.get("d")[0]["content"]) == MAX_MESSAGE_CHARS
    assert _json_safe({"roc_auc": float("nan"), "x": {"1%": float("inf")}, "ok": 0.5}) == \
        {"roc_auc": None, "x": {"1%": None}, "ok": 0.5}
    # New checkpoints carry their raw column names.
    assert raw_feature_names(lm) == lm.raw_feature_names and len(lm.raw_feature_names) == lm.n_raw


def test_help_hides_missing_bitcoin_model(lm) -> None:
    from src.app_core import RoomStore, respond_in_room

    assert "use bitcoin" not in respond_in_room({"card": lm}, RoomStore(), "r", "help")
    assert "use bitcoin" in respond_in_room({"card": lm, "bitcoin": lm}, RoomStore(), "r", "help")


def test_score_frame_keeps_bad_rows_and_matches_names_loosely(lm) -> None:
    names = raw_feature_names(lm)
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(6, len(names))), columns=[f" {n.upper()} " for n in names])
    df.iloc[2, 0] = np.nan
    out = score_frame(lm, df)
    assert out["risk"].iloc[2].startswith("not scored") and np.isnan(out["fraud_probability"].iloc[2])
    assert out["fraud_probability"].drop(index=2).notna().all()
    num = pd.DataFrame(np.random.default_rng(1).normal(size=(4, len(names))))
    num.insert(0, "Unnamed: 0", range(4))  # an exported index column is ignored in positional mode
    assert len(score_frame(lm, num)) == 4


def test_chat_rejects_non_finite_numbers(lm) -> None:
    from src.app_core import respond

    assert "ordinary number" in respond(lm, " ".join(["1e999"] * lm.n_raw))


def test_chat_api(lm, monkeypatch) -> None:
    client = TestClient(build_api({"card": lm, "bitcoin": lm}))
    r = client.post("/api/chat", json={"message": "random"}).json()
    assert r["risk"] in {"high", "elevated", "low"} and "fraud probability" in r["reply"]
    assert client.post("/api/chat", json={"message": "help"}).json()["risk"] is None
    assert client.post("/api/chat", json={"message": "use bitcoin"}).json()["model"] == "bitcoin"
    assert client.post("/api/chat", json={"message": "info"}).json()["model"] == "card"  # nothing is remembered
    assert client.post("/api/chat", json={"message": "hi", "model": "nope"}).status_code == 404
    monkeypatch.setenv("API_KEY", "s3cret")
    assert client.post("/api/chat", json={"message": "hi"}).status_code == 401


def test_old_mascot_chat_opens_the_mascot_page(lm) -> None:
    api = build_api({"card": lm})
    redirect_mascot(api)
    for path in ("/mascot", "/mascot/"):
        answer = TestClient(api).get(path, follow_redirects=False)
        assert answer.status_code == 307 and answer.headers["location"] == "/#mascot"


def test_mascot_pet_page_and_touch_icon(lm) -> None:
    assets = Path(__file__).parents[1] / "assets"
    api = build_api({"card": lm})
    assert mount_mascot_pet(api, assets / "mascot-pet") and serve_touch_icon(api, assets / "logo-180.png")
    client = TestClient(api)
    page = client.get("/pet")  # follows the redirect
    assert page.status_code == 200 and page.url.path == "/pet/"
    manifest = client.get("/pet/manifest.webmanifest").json()
    outfits = [f"sprites-{o}-{s}.png" for o in ("suit", "pajama") for s in ("winter", "spring", "summer", "autumn")]
    files = ["sprites.png", *outfits, "sw.js", "icon-180.png", *(icon["src"] for icon in manifest["icons"])]
    assert all(client.get(f"/pet/{name}").status_code == 200 for name in files)
    assert client.get("/apple-touch-icon.png").headers["content-type"] == "image/png"
    assert not mount_mascot_pet(api, assets / "nope") and not serve_touch_icon(api, assets / "nope.png")


def test_api_docs_page(lm) -> None:
    client = TestClient(build_api({"card": lm}))
    page = client.get("/docs")  # follows the redirect
    assert page.status_code == 200 and page.url.path == "/docs/" and "Scoring endpoints" in page.text
    assert all(client.get(f"/docs/{name}").status_code == 200 for name in ("terminal.png", "figtree.woff2", "favicon.png"))
    spec = client.get("/openapi.json").json()
    assert {"/api/score", "/api/rank", "/api/chat"} <= set(spec["paths"])
    schemas = spec["components"]["schemas"]
    for route, name in (("score", "ScoreRequest"), ("chat", "ChatRequest")):  # the examples on the page must work
        assert client.post(f"/api/{route}", json=schemas[name]["examples"][0]).status_code == 200
