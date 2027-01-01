"""MCP server: every tool through a real MCP client, in memory and over HTTP."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("mcp")

from mcp import Client

from src import mcp_server as srv
from src.api import build_api
from src.app_core import load_models
from src.pilot import sample_pilot_frame
from src.ranking import TRAINING_LOCK

INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}
ACCEPT = {"Accept": "application/json, text/event-stream"}


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HF_REPO_ID", "demo")
        mp.setenv("HF_REPO_ID_BITCOIN", "none")
        mp.setenv("QW_DEMO_DIR", str(tmp_path_factory.mktemp("demo")))
        mp.setenv("QW_CHECKPOINT", "/nonexistent.pt")
        return load_models()


@pytest.fixture(scope="module")
def history():
    return sample_pilot_frame(1500, amounts=True)


def call(models, tool: str, allow_files: bool = False, **args):
    """(is_error, structured result or error text) of one tool call through an in-memory client."""
    async def go():
        async with Client(srv.build_mcp(models, allow_files)) as client:
            return await client.call_tool(tool, args)

    r = asyncio.run(go())
    return r.is_error, r.content[0].text if r.is_error else r.structured_content


def test_tools_are_described_and_read_only(models) -> None:
    async def go():
        async with Client(srv.build_mcp(models)) as client:
            return (await client.list_tools()).tools

    tools = asyncio.run(go())
    assert len(tools) == 6
    for t in tools:
        assert t.name.startswith("quantumwallop_") and t.description and t.annotations.read_only_hint
        assert "ctx" not in t.input_schema["properties"]


def test_models_and_examples(models) -> None:
    _, out = call(models, "quantumwallop_list_models", include_features=True)
    assert len(out["models"]["card"]["features"]) == models["card"].n_raw
    err, out = call(models, "quantumwallop_score_example", kind="fraud")
    assert not err and out["true_label"] == "fraud" and 0 <= out["fraud_probability"] <= 1
    err, text = call(models, "quantumwallop_score_example", model="nope")
    assert err and "card" in text


def test_score_sorts_pages_and_explains_missing_columns(models) -> None:
    names = srv.raw_feature_names(models["card"])
    rows = [dict.fromkeys(names, v) for v in (0.0, 3.0, -3.0)]
    err, out = call(models, "quantumwallop_score_transactions", transactions=rows, limit=2)
    probs = [r["fraud_probability"] for r in out["results"]]
    assert not err and probs == sorted(probs, reverse=True) and out["total"] == 3 and out["next_offset"] == 2
    csv = ",".join(names) + "\n" + "\n".join(",".join(str(v) for v in r.values()) for r in rows)
    assert call(models, "quantumwallop_score_transactions", csv=csv, limit=2)[1]["results"] == out["results"]
    err, text = call(models, "quantumwallop_score_transactions", transactions=[{"amount": 5.0}])
    assert err and "missing features" in text and "quantumwallop_list_models" in text
    assert call(models, "quantumwallop_score_transactions")[0]


def test_rank_and_pilot_train_on_the_callers_rows(models, history, tmp_path) -> None:
    new = history.iloc[1200:].drop(columns="is_fraud")
    err, out = call(models, "quantumwallop_rank_transactions", history_csv=history.iloc[:1200].to_csv(index=False),
                    new_csv=new.to_csv(index=False), limit=5)
    assert not err and [r["review_rank"] for r in out["results"]] == [1, 2, 3, 4, 5] and out["total"] == 300
    first = out["results"][0]
    assert first["transaction_id"] == new.iloc[first["row"]]["transaction_id"]

    path = tmp_path / "history.csv"
    history.to_csv(path, index=False)
    err, out = call(models, "quantumwallop_run_pilot", allow_files=True, csv=str(path))
    assert not err and "pilot report" in out["result"]
    err, text = call(models, "quantumwallop_run_pilot", csv=str(path))  # a hosted server never opens files
    assert err and "cannot open files" in text
    err, text = call(models, "quantumwallop_run_pilot", csv="a,b\n1,2\n3,4")
    assert err and "label" in text and not TRAINING_LOCK.locked()
    with TRAINING_LOCK:
        err, text = call(models, "quantumwallop_run_pilot", csv=history.to_csv(index=False))
    assert err and "already training" in text


def test_leaderboard(models, monkeypatch) -> None:
    lb = {"updated_at": "x", "datasets": {"elliptic": {"rows": [{"model": "m", "pr_auc": float("nan")}], "report": {}}}}
    monkeypatch.setattr(srv, "fetch_leaderboard", lambda: lb)
    _, out = call(models, "quantumwallop_get_leaderboard", dataset="elliptic")
    assert out["datasets"]["elliptic"] == {"rows": [{"model": "m", "pr_auc": None}]}
    assert call(models, "quantumwallop_get_leaderboard", dataset="creditcard")[0]
    monkeypatch.setattr(srv, "fetch_leaderboard", lambda: None)
    assert call(models, "quantumwallop_get_leaderboard")[0]


def test_http_endpoint_checks_key_and_origin(models, monkeypatch) -> None:
    api = build_api(models)
    assert srv.mount_mcp(api, models)
    with TestClient(api) as client:
        assert client.post("/mcp", json=INIT, headers=ACCEPT).status_code == 200
        assert client.post("/mcp", json=INIT, headers={**ACCEPT, "Origin": "https://evil.example"}).status_code == 403
        monkeypatch.setenv("API_KEY", "s3cret")
        assert client.post("/mcp", json=INIT, headers=ACCEPT).status_code == 401
        for good in ({"X-API-Key": "s3cret"}, {"Authorization": "Bearer s3cret"}):
            assert client.post("/mcp", json=INIT, headers={**ACCEPT, **good}).status_code == 200
