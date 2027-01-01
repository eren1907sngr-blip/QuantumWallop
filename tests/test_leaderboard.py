"""Live leaderboard: ranking, rendering, history, fetching and the API route (offline)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import src.leaderboard as lbmod
from src.leaderboard import benchmark_dataset, history_line, leaderboard_markdown, rank_rows
from src.pilot import sample_pilot_frame
from src.pilot_html import report_html


def _row(model: str, caught: int, pr: float, quantum: bool = False) -> dict:
    return {"model": model, "quantum": quantum, "caught_1pct": caught, "recall_1pct": caught / 100,
            "precision_1pct": caught / 120, "recall_5pct": 0.5, "pr_auc": pr, "roc_auc": 0.9, "seconds": 1.0}


def test_rank_rows_orders_and_ties() -> None:
    rows = rank_rows([_row("a", 90, 0.6), _row("b", 100, 0.5), _row("c", 90, 0.6), _row("d", 90, 0.7)])
    assert [r["model"] for r in rows] == ["b", "d", "a", "c"]
    assert [r["rank"] for r in rows] == [1, 2, 3, 3]


@pytest.fixture()
def board() -> dict:
    return {"updated_at": "2026-12-23T03:00:00Z", "commit": "abc1234", "seed": 42, "errors": {"x": "boom"},
            "disclaimer": "Research demo, not financial advice.",
            "datasets": {"elliptic": {"description": "Bitcoin", "split": "by time", "n_test": 1000,
                                      "fraud_test": 60, "alerts_1pct": 10, "max_caught_1pct": 10,
                                      "rows": rank_rows([_row("QNN", 10, 0.7, True), _row("GB", 9, 0.8)])}}}


def test_markdown_and_history(board: dict) -> None:
    md = leaderboard_markdown(board)
    assert "| 1 | **QNN** |" in md and "2026-12-23 03:00:00 UTC" in md and "not updated this run" in md
    assert "not financial advice" in md
    h = json.loads(history_line(board))
    assert h["datasets"]["elliptic"][0] == {"model": "QNN", "rank": 1, "caught_1pct": 10, "pr_auc": 0.7}
    assert "No leaderboard results yet" in leaderboard_markdown({})


def test_fetch_and_api(board: dict, tmp_path, monkeypatch) -> None:
    f = tmp_path / "leaderboard.json"
    f.write_text(json.dumps(board))
    lbmod._CACHE.update(at=0.0, data=None)
    assert lbmod.fetch_leaderboard(f.as_uri(), ttl=0)["commit"] == "abc1234"
    assert lbmod.fetch_leaderboard("file:///nonexistent.json", ttl=0)["commit"] == "abc1234"  # keeps last good

    from src.api import build_router

    monkeypatch.setattr("src.api.fetch_leaderboard", lambda: board)
    app = FastAPI()
    app.include_router(build_router({}))
    r = TestClient(app).get("/api/leaderboard")
    assert r.status_code == 200 and r.json()["datasets"]["elliptic"]["rows"][0]["model"] == "QNN"
    monkeypatch.setattr("src.api.fetch_leaderboard", lambda: None)
    assert TestClient(app).get("/api/leaderboard").status_code == 503


def test_benchmark_dataset_small(monkeypatch) -> None:
    monkeypatch.setitem(lbmod.DATASETS, "synthetic",
                        ("tiny", lambda: (sample_pilot_frame(n_rows=1500), "is_fraud", "timestamp")))
    monkeypatch.setattr(lbmod, "qnn_scores", lambda s, **kw: np.random.default_rng(0).random(len(s.y_test)))
    d = benchmark_dataset("synthetic")
    assert d["n_test"] == 450 and d["rows"][0]["rank"] == 1
    assert lbmod.COMBINED_NAME in {r["model"] for r in d["rows"]}
    caught = {r["model"]: r["caught_1pct"] for r in d["rows"]}
    for key, model in (("quantum", lbmod.qnn_name(4, 5)), ("boosting", lbmod.BOOSTING_NAME),
                       ("combined", lbmod.COMBINED_NAME), ("network", lbmod.NETWORK_NAME)):
        hits = d["first_hits"][key]  # the website's charts must agree with the ranking
        assert len(hits) == 450 and hits.count("1") == d["fraud_test"]
        assert hits[:d["alerts_1pct"]].count("1") == caught[model]
    assert any(r["quantum"] for r in d["rows"]) and any(not r["quantum"] for r in d["rows"])


def test_benchmark_reports_fraud_amount_when_present(monkeypatch) -> None:
    monkeypatch.setitem(lbmod.DATASETS, "synthetic", (
        "tiny", lambda: (sample_pilot_frame(n_rows=1500, amounts=True), "is_fraud", "timestamp")))
    monkeypatch.setattr(lbmod, "qnn_scores", lambda s, **kw: np.random.default_rng(0).random(len(s.y_test)))
    d = benchmark_dataset("synthetic")
    assert all(0 <= r["amount_1pct"] <= 1 for r in d["rows"])
    lb = json.loads(json.dumps({"updated_at": "2026-12-23T03:00:00Z", "datasets": {"s": d}}))
    lb["datasets"]["s"]["report"]["field_from_a_newer_version"] = 1
    report = lbmod.dataset_report(lb, "s")
    for r in d["rows"]:  # the report and the ranking must never disagree
        if r["model"] in report.models:
            assert report.models[r["model"]]["1%"]["caught"] == r["caught_1pct"]
    assert lbmod.COMBINED_NAME in report.models and "Models last re-trained 2026-12-23" in report_html(report)
    assert lbmod.dataset_report(None, "s") is None and lbmod.dataset_report({"datasets": {"s": {}}}, "s") is None
    table = [ln for ln in leaderboard_markdown({"updated_at": "2026-12-23T03:00:00Z", "datasets": {"s": d}}).split("\n")
             if ln.startswith("|")]
    assert "Fraud amount caught" in table[0] and len({ln.count("|") for ln in table}) == 1
