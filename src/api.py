"""REST API for QuantumWallop: score transactions over HTTP (OpenAPI docs at ``/docs``).

    GET  /api/health          liveness + loaded models
    GET  /api/models          models, their input features and test metrics
    POST /api/score           {"model": "card", "transactions": [[...], ...] or [{"V1": ..}, ...]}
    POST /api/rank            {"history": [{..., "is_fraud": 0}, ...], "transactions": [{...}]} -> review order
    POST /api/chat            {"message": "example fraud", "model": "card"} -> the chat's reply + risk level
    GET  /api/leaderboard     latest live leaderboard (every model, same time split)

Set ``API_KEY`` to require an ``X-API-Key`` header on the POST routes.
Research demo, not financial advice.
"""

from __future__ import annotations

import math
import os
import secrets
from pathlib import Path
from typing import Any, Union

import pandas as pd
from fastapi import APIRouter, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .app_core import MAX_MESSAGE_CHARS, RISK_HEADLINES, LoadedModel, RoomStore, respond_in_room
from .leaderboard import fetch_leaderboard
from .pilot import MAX_PILOT_ROWS, PilotError
from .ranking import RANK_COLUMNS, TRAINING_LOCK, rank_new
from .scoring import MAX_ROWS, raw_feature_names, rows_from_records, score_rows

DISCLAIMER = "Research demo, not financial advice."
API_DOCS = Path(__file__).resolve().parents[1] / "assets" / "api-docs"  #: our page at /docs, drawn from /openapi.json


class ScoreRequest(BaseModel):
    """Transactions as lists of raw values (model column order) or as {feature: value} objects."""

    model: str = Field("card", description="Model key from /api/models, e.g. 'card' or 'bitcoin'")
    transactions: list[Union[list[float], dict[str, float]]] = Field(
        ..., min_length=1, max_length=MAX_ROWS,
        description="Raw values in the order of the model's features, or {feature: value} objects")
    top_drivers: int = Field(3, ge=0, le=10, description="How many reasons to return for each transaction")


class RankRequest(BaseModel):
    """Your labelled past transactions and the new ones to rank, as {column: value} objects."""

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "history": [{"amount": 12.5, "hour": 14, "is_fraud": 0}, {"amount": 980.0, "hour": 3, "is_fraud": 1}],
        "transactions": [{"amount": 640.0, "hour": 2}]}]})

    history: list[dict[str, Any]] = Field(..., min_length=1, max_length=MAX_PILOT_ROWS)
    transactions: list[dict[str, Any]] = Field(..., min_length=1, max_length=MAX_ROWS)
    label_column: str | None = Field(None, description="Fraud label in the history; blank = is_fraud, fraud, label...")
    time_column: str | None = Field(None, description="Left out of the features; blank = timestamp, date, time...")


class ChatRequest(BaseModel):
    """One chat message. The server keeps no history: send back the ``model`` of the last reply."""

    model_config = ConfigDict(json_schema_extra={"examples": [{"message": "example fraud", "model": "card"}]})

    message: str = Field(..., max_length=MAX_MESSAGE_CHARS)
    model: str = Field("card", description="Model answering this message, e.g. 'card' or 'bitcoin'")


def _json_safe(value: Any) -> Any:
    """Replace NaN / inf (not valid JSON) with None, recursively."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def score_example(models: dict[str, LoadedModel]) -> dict[str, Any] | None:
    """A request for ``/api/score`` that fits the first loaded model: one of its held-out fraud rows, in raw values."""
    for key, lm in models.items():
        rows = lm.examples.get("fraud")
        if rows is None or len(rows) == 0 or "pca_components" in lm.prep:
            continue
        raw = rows[:1] * lm.prep["scaler_scale"] + lm.prep["scaler_mean"] if "scaler_mean" in lm.prep else rows[:1]
        return {"model": key, "transactions": [[round(v, 4) for v in raw[0].tolist()]], "top_drivers": 3}
    return None


def build_router(models: dict[str, LoadedModel]) -> APIRouter:
    """Routes bound to the loaded models."""
    router = APIRouter(prefix="/api", tags=["scoring"])

    def check_key(key: str | None) -> None:
        expected = os.environ.get("API_KEY")
        if expected and not (key and secrets.compare_digest(key, expected)):
            raise HTTPException(status_code=401, detail="missing or wrong X-API-Key header")

    @router.get("/health")
    def health() -> dict[str, Any]:
        """Whether the server is up, and which models it has loaded."""
        return {"status": "ok", "models": list(models)}

    @router.get("/models")
    def list_models() -> dict[str, Any]:
        """Each model with its input features, in order, and its test results."""
        out = {}
        for key, lm in models.items():
            c = lm.model.cfg
            test = lm.metrics.get("test", {}) if isinstance(lm.metrics, dict) else {}
            out[key] = {"label": lm.label, "source": lm.source, "n_qubits": c.n_qubits,
                        "n_layers": c.n_layers, "features": raw_feature_names(lm),
                        "test_metrics": _json_safe({k: v for k, v in test.items()
                                                    if k in ("roc_auc", "pr_auc", "fraud_caught_at_alert_rate")})}
        return {"models": out, "disclaimer": DISCLAIMER}

    @router.get("/leaderboard")
    def leaderboard() -> dict[str, Any]:
        """The latest daily comparison of every model on the same data."""
        data = fetch_leaderboard()
        if data is None:
            raise HTTPException(status_code=503, detail="leaderboard not published yet or unreachable")
        return _json_safe(data)

    @router.post("/score")
    def score(req: ScoreRequest, x_api_key: str | None = Header(default=None)) -> dict[str, Any]:
        """Fraud probability, risk level and the strongest reasons for each transaction."""
        check_key(x_api_key)
        lm = models.get(req.model)
        if lm is None:
            raise HTTPException(status_code=404, detail=f"unknown model {req.model!r}; try {list(models)}")
        try:
            txs = req.transactions
            if all(isinstance(t, dict) for t in txs):
                rows = rows_from_records(lm, txs)
            elif all(isinstance(t, list) for t in txs):
                rows = txs
            else:
                raise ValueError("send either all lists or all objects")
            results = score_rows(lm, rows, top=req.top_drivers)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"model": req.model, "results": results, "disclaimer": DISCLAIMER}

    @router.post("/rank")
    def rank(req: RankRequest, x_api_key: str | None = Header(default=None)) -> dict[str, Any]:
        """Train on ``history`` (takes seconds to minutes), then rank ``transactions``; results keep the input order."""
        check_key(x_api_key)
        if not TRAINING_LOCK.acquire(blocking=False):
            raise HTTPException(status_code=503, detail="already training for another request; try again in a minute",
                                headers={"Retry-After": "60"})
        try:
            ranked = rank_new(pd.DataFrame(req.history), pd.DataFrame(req.transactions),
                              req.label_column, req.time_column)
        except PilotError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            TRAINING_LOCK.release()
        return {"results": ranked.table.sort_index()[list(RANK_COLUMNS)].to_dict("records"),
                "trained_on": {"rows": ranked.n_history, "fraud": ranked.fraud_history, "features": ranked.features},
                "notes": ranked.notes, "disclaimer": DISCLAIMER}

    @router.post("/chat")
    def chat(req: ChatRequest, x_api_key: str | None = Header(default=None)) -> dict[str, Any]:
        """One reply of the chat app, with the risk level when it scored a transaction."""
        check_key(x_api_key)
        if req.model not in models:
            raise HTTPException(status_code=404, detail=f"unknown model {req.model!r}; try {list(models)}")
        rooms = RoomStore()  # one-message room: gives the chat's model switching without shared state
        rooms.set_model("api", req.model)
        reply = respond_in_room(models, rooms, "api", req.message)
        risk = next((level for level, headline in RISK_HEADLINES.items() if headline in reply), None)
        return {"reply": reply, "risk": risk, "model": rooms.get_model("api"), "disclaimer": DISCLAIMER}

    return router


def build_api(models: dict[str, LoadedModel]) -> FastAPI:
    """FastAPI app with the scoring routes; the Gradio UI is mounted on it at ``/``.

    ``/docs`` is our own page (``assets/api-docs``), or FastAPI's if that folder is missing.
    """
    own_docs = (API_DOCS / "index.html").exists()
    api = FastAPI(title="QuantumWallop API", version="1.0",
                  description="Hybrid quantum-classical fraud scoring. " + DISCLAIMER,
                  docs_url=None if own_docs else "/docs")
    api.include_router(build_router(models))
    example, plain_openapi = score_example(models), api.openapi

    def openapi() -> dict[str, Any]:
        spec = plain_openapi()
        if example:
            spec["components"]["schemas"]["ScoreRequest"]["examples"] = [example]
        return spec

    api.openapi = openapi
    if own_docs:
        api.add_api_route("/docs", lambda: RedirectResponse("/docs/"), include_in_schema=False)
        api.mount("/docs/", StaticFiles(directory=API_DOCS, html=True))
    return api


def mount_mascot_chat(api: FastAPI, folder: Path) -> bool:
    """Serve the prebuilt mascot chat at ``/mascot/``; returns whether it is on.

    The page has no login, so it stays off on servers that set ``APP_PASSWORD`` or ``API_KEY``.
    """
    if os.environ.get("APP_PASSWORD") or os.environ.get("API_KEY") or not (folder / "index.html").exists():
        return False
    api.add_api_route("/mascot", lambda: RedirectResponse("/mascot/"), include_in_schema=False)
    api.mount("/mascot/", StaticFiles(directory=folder, html=True))
    return True


def mount_mascot_pet(api: FastAPI, folder: Path) -> bool:
    """Serve the full-screen mascot at ``/pet/``, which a phone can install with its own icon.

    A static page that calls no model and holds no data, so it needs no login. Returns whether it is on.
    """
    if not (folder / "index.html").exists():
        return False
    api.add_api_route("/pet", lambda: RedirectResponse("/pet/"), include_in_schema=False)
    api.mount("/pet/", StaticFiles(directory=folder, html=True))
    return True


def serve_touch_icon(api: FastAPI, icon: Path) -> bool:
    """Serve ``icon`` where iPhones look for a site's Home Screen icon (else they draw a letter)."""
    if not icon.exists():
        return False
    for path in ("/apple-touch-icon.png", "/apple-touch-icon-precomposed.png"):
        api.add_api_route(path, lambda: FileResponse(icon), include_in_schema=False)
    return True
