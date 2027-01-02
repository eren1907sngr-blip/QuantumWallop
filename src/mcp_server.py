"""MCP server: lets Claude and other AI assistants use QuantumWallop as a set of tools.

Hosted next to the app at ``/mcp`` (Streamable HTTP, mounted by ``app.py``), or local over stdio::

    claude mcp add --transport http quantumwallop https://app.quantumwallop.atmaca.company/mcp
    python -m src.mcp_server        # local: also accepts paths to .csv files on your machine

Every tool is read-only: uploads are used in memory and nothing is stored. ``API_KEY`` protects the hosted
endpoint (``Authorization: Bearer`` or ``X-API-Key``). Web pages on other sites are refused (Origin check);
list the ones to allow in ``MCP_ALLOWED_ORIGINS``, comma-separated. Research demo, not financial advice.
"""

# No "from __future__ import annotations" here: the tools' parameter descriptions use local variables.
import io
import math
import os
import random
import secrets
import sys
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager, contextmanager, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import pandas as pd
import torch
from pydantic import Field

from .app_core import LoadedModel, load_models
from .leaderboard import dataset_report, fetch_leaderboard
from .pilot import MAX_PILOT_ROWS, PilotError, report_markdown, run_pilot
from .ranking import RANK_COLUMNS, TRAINING_LOCK, rank_new
from .scoring import MAX_ROWS, raw_feature_names, rows_from_records, score_frame, score_inputs

try:
    from mcp.server.mcpserver import Context, MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.server.transport_security import TransportSecuritySettings
    from mcp.types import ToolAnnotations
except ImportError:  # optional: needs Python 3.11; the app then runs without /mcp
    MCPServer = Context = ToolAnnotations = None

if TYPE_CHECKING:
    from fastapi import FastAPI

DISCLAIMER = "Research demo, not financial advice."
MAX_BODY_BYTES = 20 * 1024 * 1024  # same as the app's file upload limit
INSTRUCTIONS = (
    "QuantumWallop scores transactions for fraud with small hybrid quantum-classical neural networks.\n"
    "- The published models ('card', 'bitcoin') only accept their own anonymised columns. To see one work, call "
    "quantumwallop_score_example.\n"
    "- For someone's own transactions, use quantumwallop_rank_transactions (needs past rows labelled 0/1 for "
    "fraud), or quantumwallop_run_pilot to measure how much fraud would have been caught.\n"
    "- quantumwallop_get_leaderboard compares the quantum models with classical ones; report classical wins "
    "plainly.\n"
    "- Results are from a research demo. They are not financial advice and not proof that a person committed fraud."
)

Dataset = Literal["elliptic", "creditcard", "synthetic"]
CSV_HELP = "CSV text with a header row"
LabelColumn = Annotated[str | None, Field(description="Name of the 0/1 fraud column; blank = is_fraud, fraud, label...")]
TimeColumn = Annotated[str | None, Field(description="Name of the time column; blank = timestamp, date, time...")]
Limit = Annotated[int, Field(ge=1, le=200, description="Most rows to return")]
Offset = Annotated[int, Field(ge=0, description="Rows to skip, for the next page")]


def _clean(value: Any) -> Any:
    """Plain JSON values: numpy scalars unwrapped, NaN / inf as None, containers converted recursively."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if hasattr(value, "item"):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _page(rows: pd.DataFrame, limit: int, offset: int) -> dict[str, Any]:
    """One page of a table, with what a caller needs to ask for the next one."""
    end = offset + limit
    return {"results": _clean(rows.iloc[offset:end].to_dict("records")), "total": len(rows),
            "next_offset": end if end < len(rows) else None}


def read_csv(source: str, max_rows: int, allow_files: bool) -> pd.DataFrame:
    """A table from CSV text, or from a ``.csv`` path when the server runs on the caller's own machine."""
    text = source.strip()
    if "\n" not in text and text.lower().endswith(".csv"):
        if not allow_files:
            raise ToolError("This server is remote and cannot open files. Send the CSV text itself, or run the "
                            "server locally (python -m src.mcp_server) to use file paths.")
        path = Path(text).expanduser()
        if not path.is_file():
            raise ToolError(f"No file at {path}. Check the path.")
        buffer: Any = path
    else:
        buffer = io.StringIO(text)
    try:
        df = pd.read_csv(buffer, nrows=max_rows + 1)
    except Exception as exc:
        raise ToolError(f"Could not read the CSV: {exc}") from exc
    if df.empty:
        raise ToolError("The CSV has no data rows. Send a header row and at least one transaction.")
    if len(df) > max_rows:
        raise ToolError(f"Too many rows: at most {max_rows:,}.")
    return df


@contextmanager
def _training() -> Iterator[None]:
    """Hold the server's single training slot and turn data problems into messages the assistant can act on."""
    if not TRAINING_LOCK.acquire(blocking=False):
        raise ToolError("The server is already training for another request. Try again in a minute.")
    try:
        yield
    except PilotError as exc:
        raise ToolError(str(exc)) from exc
    finally:
        TRAINING_LOCK.release()


def _reporter(ctx: Context) -> Callable[[float, str], None]:
    """Progress callback for training code, which runs in a worker thread."""
    import anyio.from_thread

    return lambda share, message: anyio.from_thread.run(ctx.report_progress, share, 1.0, message)


def build_mcp(models: dict[str, LoadedModel], allow_files: bool = False) -> MCPServer:
    """The MCP server with its tools bound to the loaded models.

    ``allow_files`` lets CSV arguments be local file paths. Only for stdio: a hosted server must not read its disk.
    """
    mcp = MCPServer("quantumwallop_mcp", title="QuantumWallop", instructions=INSTRUCTIONS, log_level="WARNING",
                    website_url="https://github.com/eren1907sngr-blip/QuantumWallop")
    csv_help = CSV_HELP + (", or the path of a .csv file" if allow_files else "")

    def read_only(title: str, **hints: bool) -> ToolAnnotations:
        return ToolAnnotations(title=title, read_only_hint=True, destructive_hint=False,
                               **{"idempotent_hint": True, "open_world_hint": False, **hints})

    def pick(model: str) -> LoadedModel:
        if model not in models:
            raise ToolError(f"Unknown model {model!r}. Available: {', '.join(models)}.")
        return models[model]

    @mcp.tool(annotations=read_only("List fraud models"))
    def quantumwallop_list_models(
        include_features: Annotated[bool, Field(description="Also list every input column (165 for bitcoin)")] = False,
    ) -> dict[str, Any]:
        """List the published fraud models with their circuit size, input columns and test results.

        Call with include_features=true before scoring, to get the exact column names a model needs.
        """
        out = {}
        for key, lm in models.items():
            names, cfg = raw_feature_names(lm), lm.model.cfg
            test = lm.metrics.get("test", {}) if isinstance(lm.metrics, dict) else {}
            out[key] = {"label": lm.label, "source": lm.source, "n_qubits": cfg.n_qubits, "n_layers": cfg.n_layers,
                        "n_features": len(names), "features": names if include_features else [*names[:3], "..."],
                        "risk_cutoffs": dict(zip(("high", "elevated"), lm.cutoffs, strict=True)),
                        "test_metrics": {k: test[k] for k in ("roc_auc", "pr_auc", "fraud_caught_at_alert_rate")
                                         if k in test}}
        return _clean({"models": out, "disclaimer": DISCLAIMER})

    @mcp.tool(annotations=read_only("Score a real example", idempotent_hint=False))
    def quantumwallop_score_example(
        model: Annotated[str, Field(description="'card' or 'bitcoin'")] = "card",
        kind: Annotated[Literal["fraud", "normal"], Field(description="True label of the example")] = "fraud",
        include_values: Annotated[bool, Field(description="Also return the transaction's input values, e.g. to change "
                                                          "one and score it again")] = False,
    ) -> dict[str, Any]:
        """Score a random held-out transaction whose true label is known. Needs no data from the user.

        The model can be wrong: compare true_label with risk, and say so when they disagree.
        """
        lm = pick(model)
        rows = lm.examples.get(kind)
        if rows is None or len(rows) == 0:
            raise ToolError(f"The {model} model has no stored {kind} examples. Try another model.")
        x = rows[random.randrange(len(rows))].unsqueeze(0)
        result = {"model": model, "true_label": kind, **score_inputs(lm, x)[0]}
        if include_values:
            if "pca_components" in lm.prep:
                raise ToolError("This model stores compressed examples, so the input values are not available. "
                                "Call again with include_values=false.")
            raw = x * lm.prep["scaler_scale"] + lm.prep["scaler_mean"] if "scaler_mean" in lm.prep else x
            result["transaction"] = dict(zip(raw_feature_names(lm), raw[0].to(torch.float64).tolist(), strict=True))
        return _clean({**result, "disclaimer": DISCLAIMER})

    @mcp.tool(annotations=read_only("Score transactions"))
    def quantumwallop_score_transactions(
        model: Annotated[str, Field(description="'card' or 'bitcoin'")] = "card",
        transactions: Annotated[list[dict[str, float]] | None, Field(
            max_length=MAX_ROWS, description="Rows as {column: value} with every column of the model")] = None,
        csv: Annotated[str | None, Field(description=f"Instead of transactions: {csv_help}, up to {MAX_ROWS:,} rows")] = None,
        limit: Limit = 20,
        offset: Offset = 0,
    ) -> dict[str, Any]:
        """Score transactions that already have the columns of a published model, riskiest first.

        Returns counts per risk level and, per row, fraud_probability, risk (high, elevated or low)
        and the columns that moved the score most. The score from which a
        row is high or elevated differs per model: risk_cutoffs in quantumwallop_list_models. `row` is the 0-based
        position in the input. For data with other columns, use quantumwallop_rank_transactions.
        """
        lm = pick(model)
        if bool(transactions) == bool(csv):
            raise ToolError("Send either transactions or csv, with at least one row.")
        try:
            df = (read_csv(csv, MAX_ROWS, allow_files) if csv
                  else pd.DataFrame(rows_from_records(lm, transactions), columns=raw_feature_names(lm)))
            scored = score_frame(lm, df)
        except ValueError as exc:
            raise ToolError(f"{exc}. Call quantumwallop_list_models with include_features=true for the exact columns, "
                            "or use quantumwallop_rank_transactions for data with its own columns.") from exc
        scored.insert(0, "row", range(len(scored)))
        table = scored[["row", "fraud_probability", "risk", "top_drivers"]].sort_values(
            "fraud_probability", ascending=False, kind="stable")
        return {"model": model, "risk_counts": _clean(scored["risk"].value_counts().to_dict()),
                **_page(table, limit, offset), "disclaimer": DISCLAIMER}

    @mcp.tool(annotations=read_only("Rank your own transactions"))
    def quantumwallop_rank_transactions(
        history_csv: Annotated[str, Field(description=f"Past transactions with a 0/1 fraud column: {csv_help}. At least 10 "
                                                      f"fraud and 10 normal rows, up to {MAX_PILOT_ROWS:,}")],
        new_csv: Annotated[str, Field(description=f"New transactions with the same columns: {csv_help}, up to "
                                                  f"{MAX_ROWS:,} rows")],
        ctx: Context,
        label_column: LabelColumn = None,
        time_column: TimeColumn = None,
        limit: Limit = 20,
        offset: Offset = 0,
    ) -> dict[str, Any]:
        """Train on someone's own labelled history, then put their new transactions in review order.

        Works with any columns (numbers and repeating text); a customer or card column plus a time column helps most. Trains a
        quantum ensemble, gradient boosting and a random forest, which takes seconds to minutes, and trains again for every call and page, so ask for enough rows at once. Scores
        only compare rows of the same call; they are not fraud probabilities. `row` is the 0-based position in new_csv.
        """
        history, new = read_csv(history_csv, MAX_PILOT_ROWS, allow_files), read_csv(new_csv, MAX_ROWS, allow_files)
        with _training():
            ranked = rank_new(history, new, label_column, time_column, progress=_reporter(ctx))
        table = ranked.table
        own = [c for c in table.columns if c not in RANK_COLUMNS and c != "row"][:6]  # enough to recognise a row
        table = table[[*RANK_COLUMNS, *own]]
        table.insert(1, "row", table.index)
        return {**_page(table, limit, offset),
                "trained_on": {"rows": ranked.n_history, "fraud": ranked.fraud_history, "features": ranked.features},
                "notes": ranked.notes, "disclaimer": DISCLAIMER}

    @mcp.tool(annotations=read_only("Run a pilot report", open_world_hint=True))
    def quantumwallop_run_pilot(
        ctx: Context,
        csv: Annotated[str | None, Field(description=f"Past transactions with a 0/1 fraud column: {csv_help}, up to "
                                                     f"{MAX_PILOT_ROWS:,} rows")] = None,
        dataset: Annotated[Dataset | None, Field(
            description="Instead of csv: the finished report on public data (elliptic = Bitcoin, creditcard = card "
                        "payments, synthetic = made-up sample)")] = None,
        label_column: LabelColumn = None,
        time_column: TimeColumn = None,
        amount_column: Annotated[str | None, Field(description="Name of the amount column; blank = amount, amt...")] = None,
    ) -> str:
        """Measure how much known fraud would have been caught on past transactions, as a Markdown report.

        Trains on the earlier rows and tests on the later ones, for quantum and classical models on the same split.
        Training on csv takes seconds to minutes; a public dataset's report is ready at once.
        """
        if bool(csv) == bool(dataset):
            raise ToolError("Send either csv or dataset.")
        if dataset:
            result = dataset_report(fetch_leaderboard(), dataset)
            if result is None:
                raise ToolError("That report is not available right now. Try again in a few minutes.")
            return report_markdown(result)
        df = read_csv(csv, MAX_PILOT_ROWS, allow_files)
        with _training():
            return report_markdown(run_pilot(df, label_column=label_column, time_column=time_column,
                                             amount_column=amount_column, progress=_reporter(ctx)))

    @mcp.tool(annotations=read_only("Compare models", open_world_hint=True))
    def quantumwallop_get_leaderboard(
        dataset: Annotated[Dataset | None, Field(description="One dataset only; blank = all")] = None,
    ) -> dict[str, Any]:
        """Latest daily benchmark of every quantum and classical model on the same time split.

        Ranked by known fraud caught in the riskiest 1% of transactions (recall_1pct), then PR-AUC. precision_1pct is
        the share of those alerts that were fraud; amount_1pct the share of the fraud amount, where known.
        """
        data = fetch_leaderboard()
        if not data:
            raise ToolError("The leaderboard is not reachable right now. Try again in a few minutes.")
        sets = {k: {f: v for f, v in d.items() if f not in ("report", "first_hits")} for k, d in data.get("datasets", {}).items()
                if dataset in (None, k)}
        if not sets:
            raise ToolError(f"The latest run has no results for {dataset}. Leave dataset blank to see what it has.")
        return _clean({"updated_at": data.get("updated_at"), "datasets": sets, "disclaimer": DISCLAIMER})

    return mcp


class _KeyGuard:
    """ASGI wrapper that asks for ``API_KEY``, when the server sets one, like the REST API's POST routes."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        from starlette.datastructures import Headers
        from starlette.responses import JSONResponse

        expected, headers = os.environ.get("API_KEY"), Headers(scope=scope)
        scheme, _, token = headers.get("authorization", "").partition(" ")
        given = headers.get("x-api-key") or (token.strip() if scheme.lower() == "bearer" else "")
        if expected and not secrets.compare_digest(given.encode(), expected.encode()):
            refusal = JSONResponse({"error": "missing or wrong API key (Authorization: Bearer or X-API-Key)"}, 401,
                                   headers={"WWW-Authenticate": "Bearer"})
            return await refusal(scope, receive, send)
        await self.app(scope, receive, send)


def mount_mcp(api: "FastAPI", models: dict[str, LoadedModel]) -> bool:
    """Serve the tools at ``/mcp``; returns whether it is on. Call before mounting Gradio, which takes every path."""
    if MCPServer is None:
        return False
    from starlette.routing import Route

    mcp = build_mcp(models)
    origins = [o.strip() for o in os.environ.get("MCP_ALLOWED_ORIGINS", "").split(",") if o.strip()]
    # The Origin check alone stops web pages from reaching a local server (DNS rebinding), so any hostname works.
    security = TransportSecuritySettings(validate_host=False, allowed_origins=origins)
    endpoint = mcp.streamable_http_app(stateless_http=True, max_request_body_size=MAX_BODY_BYTES,
                                       transport_security=security)
    api.router.routes.append(Route("/mcp", _KeyGuard(endpoint), include_in_schema=False))
    outer = api.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app: "FastAPI"):
        async with outer(app) as state, mcp.session_manager.run():
            yield state

    api.router.lifespan_context = lifespan
    return True


def main() -> None:
    """Run over stdio for a local MCP client. Standard output carries the protocol, so loading logs go to stderr."""
    if MCPServer is None:
        raise SystemExit('The MCP server needs Python 3.11+ and: pip install "mcp>=2.4,<3"')
    with redirect_stdout(sys.stderr):
        models = load_models()
    build_mcp(models, allow_files=True).run()


if __name__ == "__main__":
    main()
