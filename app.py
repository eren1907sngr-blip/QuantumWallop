"""QuantumWallop app: chat with the hybrid quantum fraud model, score CSV files, or call the REST API.

Open the same URL (and the same room name) on every device; messages sync live between them.
The REST API (``src/api.py``) is served next to the UI: docs at ``/docs``, scoring at ``/api/score``.

    python app.py                         # local: http://localhost:7860
    QW_SHARE=1 python app.py              # temporary public link (e.g. from Colab) for your phone
    APP_PASSWORD=secret python app.py     # require a login (username: any of APP_USER, default "eren")

On Hugging Face Spaces this file is the entry point (see scripts/deploy_space.py).
"""

from __future__ import annotations

# ruff: noqa: E402  (the thread limit has to be set before the other imports)
from src.cpu_limit import limit_threads

limit_threads()  # must run before PyTorch and scikit-learn load

import os
import tempfile
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd

from src import app_pages as ui
from src.api import build_api, mount_mascot_chat, mount_mascot_pet, score_example, serve_touch_icon
from src.app_core import MAX_MESSAGE_CHARS, RoomStore, load_models, respond_in_room
from src.leaderboard import dataset_report, fetch_leaderboard
from src.mcp_server import mount_mcp
from src.pilot import MAX_PILOT_ROWS, PilotError, PilotResult, report_markdown, run_pilot, sample_pilot_frame
from src.pilot_html import REPORT_CSS, report_body, report_html
from src.ranking import RANK_COLUMNS, Ranking, rank_new
from src.scoring import MAX_ROWS, raw_feature_names, score_frame

MODELS = load_models()
ROOMS = RoomStore()
for _key, _lm in MODELS.items():
    print(f"Loaded {_key}:", _lm.source)

ASSETS = Path(__file__).resolve().parent / "assets"
_logo = ASSETS / "logo-180.png"
AUTO = ("Auto-detect", "")  #: first choice of the column menus


def send(room: str, text: str):
    room = RoomStore.normalize(room)
    text = (text or "").strip()[:MAX_MESSAGE_CHARS]
    if text:
        ROOMS.append(room, "user", text)
        ROOMS.append(room, "assistant", respond_in_room(MODELS, ROOMS, room, text))
    return ROOMS.get(room), ""


def quick(room: str, text: str):
    return send(room, text)[0]


def refresh(room: str):
    return ROOMS.get(room)


def clear(room: str):
    ROOMS.clear(room)
    return []


def _show(value):
    """Fill an output that stays hidden until there is something to show."""
    return gr.update(value=value, visible=value is not None)


def column_choices(file, count: int = 1):
    """New choices for ``count`` column menus: the columns of the uploaded CSV, auto-detect first."""
    names: list[str] = []
    if file is not None:
        try:
            names = [str(c) for c in pd.read_csv(file if isinstance(file, str) else file.name, nrows=0).columns]
        except Exception:  # an unreadable file is reported when the visitor presses the button
            names = []
    menu = gr.update(choices=[AUTO, *((n, n) for n in names)], value="")
    return [menu] * count if count > 1 else menu


def model_columns(model_key: str) -> str:
    """Score CSV tab: which columns the chosen model reads."""
    names = raw_feature_names(MODELS.get(model_key, MODELS["card"]))
    return (f"Reads its {len(names)} columns ({', '.join(names[:3])}, ...) by name, or the numeric columns in order. "
            "Other columns are kept in the result.")


def score_file(file, model_key: str):
    """Batch tab: score an uploaded CSV and return a preview, a downloadable CSV and a summary."""
    if file is None:
        return _show(None), _show(None), "Upload a CSV first."
    lm = MODELS.get(model_key, MODELS["card"])
    try:
        df = pd.read_csv(file if isinstance(file, str) else file.name, nrows=MAX_ROWS + 1)
        if len(df) > MAX_ROWS:
            return _show(None), _show(None), f"Please upload at most {MAX_ROWS} rows."
        out = score_frame(lm, df)
    except Exception as exc:  # bad file / wrong columns: show the reason in the UI
        return _show(None), _show(None), f"Couldn't score this file: {exc}"
    path = Path(tempfile.mkdtemp()) / "quantumwallop_scored.csv"
    out.to_csv(path, index=False)
    counts = out["risk"].value_counts()
    skipped = int(out["fraud_probability"].isna().sum())
    summary = (f"Scored **{len(out) - skipped}** transactions with the {lm.label} model: "
               f"🚨 {counts.get('high', 0)} high, ⚠️ {counts.get('elevated', 0)} elevated, "
               f"✅ {counts.get('low', 0)} low risk."
               + (f" {skipped} rows had missing values and were not scored." if skipped else "")
               + " Research demo, not financial advice.")
    result_cols = ["fraud_probability", "risk", "top_drivers"]
    id_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])][:2]
    preview = out.sort_values("fraud_probability", ascending=False).head(50)[id_cols + result_cols]
    return _show(preview), _show(str(path)), summary


def _rank_outputs(r: Ranking):
    """Preview, downloadable CSV and summary for a ranked upload."""
    path = Path(tempfile.mkdtemp()) / "quantumwallop_review_list.csv"
    r.table.to_csv(path, index=False)
    top = max(1, round(0.01 * len(r.table)))
    summary = (f"Ranked **{len(r.table):,}** new transactions, riskiest first, after training on {r.n_history:,} past ones "
               f"({r.fraud_history:,} fraud). Reviewing 1% means the first {top:,}. {' '.join(r.notes)}\n\n"
               "The scores only compare rows of this file; they are not fraud probabilities. "
               "Research demo, not financial advice.")
    others = [c for c in r.table.columns if c not in RANK_COLUMNS][:5]
    preview = r.table.head(50)[[*RANK_COLUMNS, *others]].round(3).rename(columns=lambda c: str(c).removesuffix("_score"))
    return _show(preview.rename(columns={"review_rank": "rank"})), _show(str(path)), summary


def rank_files(history, new, label_col: str, time_col: str, progress=gr.Progress()):  # noqa: B008 (Gradio API)
    """Score CSV tab: train on the visitor's labelled history, then rank their new transactions."""
    if history is None or new is None:
        return _show(None), _show(None), "Upload both files first: past transactions with labels, and the new ones."
    try:
        past, fresh = (pd.read_csv(f if isinstance(f, str) else f.name, nrows=n + 1)
                       for f, n in ((history, MAX_PILOT_ROWS), (new, MAX_ROWS)))
        ranked = rank_new(past, fresh, (label_col or "").strip() or None, (time_col or "").strip() or None,
                          progress=lambda f, msg: progress(f, desc=msg))
    except Exception as exc:  # bad file / wrong columns: show the reason in the UI
        return _show(None), _show(None), f"Couldn't rank these files: {exc}"
    return _rank_outputs(ranked)


@lru_cache(maxsize=1)
def _sample_ranking() -> Ranking:
    df = sample_pilot_frame(amounts=True)
    ranked = rank_new(df.iloc[:5000], df.iloc[5000:].drop(columns="is_fraud"))
    ranked.notes.append("This is synthetic sample data, not real transactions.")
    return ranked


def rank_sample(progress=gr.Progress()):  # noqa: B008 (Gradio API)
    """Score CSV tab: the ranking on synthetic data (trained once per server start)."""
    progress(0, desc="Training on the sample data")
    return _rank_outputs(_sample_ranking())


def _pilot_outputs(result: PilotResult):
    """Status message (none), report and the two downloadable report files for the Pilot tab."""
    folder = Path(tempfile.mkdtemp())
    page, text = folder / "quantumwallop_pilot_report.html", folder / "quantumwallop_pilot_report.md"
    page.write_text(report_html(result), encoding="utf-8")
    text.write_text(report_markdown(result), encoding="utf-8")
    return "", report_body(result), [str(page), str(text)]


def pilot_report(file, label_col: str, time_col: str, amount_col: str, progress=gr.Progress()):  # noqa: B008 (Gradio API)
    """Pilot tab: train on the prospect's earlier labelled rows, test on later ones; message, report, files."""
    if file is None:
        return "Upload a CSV first, or press **Try it on sample data**.", "", None
    try:
        df = pd.read_csv(file if isinstance(file, str) else file.name, nrows=MAX_PILOT_ROWS + 1)
        progress(0, desc="Reading file")
        result = run_pilot(df, label_column=(label_col or "").strip() or None,
                           time_column=(time_col or "").strip() or None,
                           amount_column=(amount_col or "").strip() or None,
                           progress=lambda f, msg: progress(f, desc=msg))
    except PilotError as exc:
        return f"Can't run a pilot on this file: {exc}", "", None
    except Exception as exc:  # unreadable file
        return f"Couldn't read this file: {exc}", "", None
    return _pilot_outputs(result)


@lru_cache(maxsize=1)
def _sample_result() -> PilotResult:
    """The sample pilot never changes, so it is trained once per server start."""
    result = run_pilot(sample_pilot_frame(amounts=True))
    result.notes.append("This is synthetic sample data, not real transactions.")
    return result


def pilot_try_sample(progress=gr.Progress()):  # noqa: B008 (Gradio API)
    """Pilot tab: one-click pilot on the synthetic sample, so visitors see a report without a file."""
    progress(0, desc="Training on the sample data")
    return _pilot_outputs(_sample_result())


def pilot_real_data(name: str):
    """Pilot tab: the report on a public real dataset, re-run daily with the leaderboard (nothing trains here)."""
    result = dataset_report(fetch_leaderboard(), name)
    if result is None:
        return "This report isn't available right now. Try again in a few minutes.", "", None
    return _pilot_outputs(result)


def pilot_sample():
    """A synthetic labelled history to try the pilot tab without real data."""
    path = Path(tempfile.mkdtemp()) / "quantumwallop_pilot_sample.csv"
    sample_pilot_frame(amounts=True).to_csv(path, index=False)
    return gr.update(value=str(path), visible=True)


def leaderboard_view(force: bool = False) -> tuple[str, str]:
    """Leaderboard tab: date and results published by the scheduled GitHub Action."""
    data = fetch_leaderboard(ttl=0 if force else 600)
    return ui.updated_line(data), ui.boards(data)


def on_load(request: gr.Request):
    """Open the room named in the address (``?room=``)."""
    room = RoomStore.normalize(request.query_params.get("room", "main")) if request else "main"
    return room, ROOMS.get(room)


def html(value: str, **kwargs) -> gr.HTML:
    """A piece of our own page, without Gradio's text styles."""
    return gr.HTML(value, apply_default_css=False, padding=False, **kwargs)


def csv_box(label: str, *classes: str) -> gr.File:
    """Upload box for one CSV file."""
    return gr.File(label=label, file_types=[".csv"], elem_classes=["drop", *classes])


def column_menu(label: str) -> gr.Dropdown:
    """Menu to pick a column; it fills once a file is chosen."""
    return gr.Dropdown([AUTO], value="", label=label, interactive=True)


with gr.Blocks(title="QuantumWallop") as demo:
    html(ui.menu(), elem_id="menu")
    with gr.Column(elem_id="page-chat", elem_classes="page"):
        with gr.Row(elem_classes="top"):
            html(ui.title("Transaction assistant", "Hybrid quantum-classical fraud detection chat."))
            with gr.Column(elem_classes="room", min_width=0):
                with gr.Row():
                    room = gr.Textbox(value="main", label="Room", elem_id="room", min_width=0, max_lines=1)
                    clear_btn = gr.Button("Clear room", elem_classes="soft", min_width=0)
                html("<small>Use the same room name on every device.</small>")
        with gr.Column(elem_id="talk"):  # the greeting gives way to the conversation (see app.css)
            html(ui.hello(), elem_classes="empty-only")
            chat = gr.Chatbot(elem_id="chat", buttons=["copy"], label="QuantumWallop", show_label=False, height=None)
            with gr.Row(elem_classes="chips"):
                chips = [gr.Button(t, min_width=0) for t in
                         ((("use card", "use bitcoin") if "bitcoin" in MODELS else ())
                          + ("example fraud", "example normal", "random", "circuit", "info", "help"))]
            html(ui.numbers_note(MODELS["card"].n_raw, MODELS["card"].n_inputs), elem_classes="empty-only")
        with gr.Row(elem_classes="ask"):
            msg = gr.Textbox(placeholder="Enter a command or transaction features...", label="Message", show_label=False,
                             autofocus=True, elem_id="message", min_width=0, max_lines=1)
            send_btn = gr.Button("Send", variant="primary", elem_id="send", min_width=0)
        html(ui.footer())

    with gr.Column(elem_id="page-score", elem_classes="page"):
        html(ui.title("Score transactions", f"Upload up to {MAX_ROWS:,} transactions to get fraud probability, risk level and top drivers."))
        with gr.Row(elem_classes="split"):
            csv_in = csv_box("Transactions CSV", "plain")
            with gr.Column(min_width=0):
                model_pick = gr.Dropdown([(lm.label, k) for k, lm in MODELS.items()], value="card", label="Model")
                model_note = gr.Markdown(model_columns("card"), elem_classes="hint")
        score_btn = gr.Button("Score file", variant="primary")
        summary = gr.Markdown(elem_classes="result")
        csv_out = gr.File(label="Download scored CSV", visible=False)
        preview = gr.Dataframe(label="Highest-risk rows (top 50)", wrap=True, visible=False, elem_classes="wide")
        model_pick.change(model_columns, model_pick, model_note)
        score_btn.click(score_file, [csv_in, model_pick], [preview, csv_out, summary])
        html("<hr>" + ui.section("Your own columns", "Train on labeled past transactions and rank new transactions with matching columns. "
                                 f"Up to {MAX_PILOT_ROWS:,} past rows. Processed in memory, not stored."))
        with gr.Row(elem_classes="halves"):
            hist_in = csv_box("Past transactions with labels (CSV)", "tagged")
            new_in = csv_box("New transactions, same columns (CSV)", "tagged")
        with gr.Row(elem_classes="halves"):
            with gr.Column(min_width=0):
                rank_label = column_menu("Label column")
                html("<small><em>Optional.</em></small>")
            with gr.Column(min_width=0):
                rank_time = column_menu("Time column")
                html("<small><em>Optional.</em></small>")
        with gr.Row(elem_classes="halves"):
            rank_btn = gr.Button("Rank new transactions", variant="primary", min_width=0)
            rank_try_btn = gr.Button("Try it on sample data", elem_classes="soft", min_width=0)
        rank_md = gr.Markdown(elem_classes="result")
        rank_out = gr.File(label="Download the review list (CSV)", visible=False)
        rank_preview = gr.Dataframe(label="First 50 to review", wrap=True, visible=False, elem_classes="wide")
        hist_in.change(lambda f: column_choices(f, 2), hist_in, [rank_label, rank_time])
        rank_btn.click(rank_files, [hist_in, new_in, rank_label, rank_time], [rank_preview, rank_out, rank_md])
        rank_try_btn.click(rank_sample, None, [rank_preview, rank_out, rank_md])
        html(ui.footer())

    with gr.Column(elem_id="page-pilot", elem_classes="page"):
        html(ui.title("Run a fraud detection pilot", f"Test up to {MAX_PILOT_ROWS:,} labeled past transactions. Compare fraud caught in the "
                      "riskiest 1% against classical models. Data is processed in memory, not stored."))
        with gr.Row(elem_classes="halves"):
            pilot_in = csv_box("Labelled transactions CSV", "headed")
            with gr.Column(elem_classes="mapping", min_width=0):
                html(ui.section("Column mapping"))
                pilot_label = column_menu("Label column")
                pilot_time = column_menu("Time column")
                pilot_amount = column_menu("Amount column")
        pilot_btn = gr.Button("Run pilot", variant="primary")
        html(ui.section("Explore sample data"))
        with gr.Row(elem_classes="samples"):
            btc_btn, card_btn, try_btn, sample_btn = (
                gr.Button(t, min_width=0) for t in
                ("Real Bitcoin data", "Real card payments", "Try it on sample data", "Download sample CSV"))
        sample_out = gr.File(label="Sample labelled history (synthetic)", visible=False)
        pilot_md = gr.Markdown(elem_classes="result")
        pilot_html_out = gr.HTML(apply_default_css=False)
        pilot_out = gr.File(label="Download your report", file_count="multiple", interactive=False, elem_id="report-files")
        pilot_in.change(lambda f: column_choices(f, 3), pilot_in, [pilot_label, pilot_time, pilot_amount])
        pilot_btn.click(pilot_report, [pilot_in, pilot_label, pilot_time, pilot_amount], [pilot_md, pilot_html_out, pilot_out])
        btc_btn.click(lambda: pilot_real_data("elliptic"), None, [pilot_md, pilot_html_out, pilot_out])
        card_btn.click(lambda: pilot_real_data("creditcard"), None, [pilot_md, pilot_html_out, pilot_out])
        try_btn.click(pilot_try_sample, None, [pilot_md, pilot_html_out, pilot_out])
        sample_btn.click(pilot_sample, None, sample_out)
        html(ui.footer())

    with gr.Column(elem_id="page-leaderboard", elem_classes="page"):
        html(ui.title("Model leaderboard", "Retrained and tested daily and after code changes. Same data split for all models."))
        with gr.Row(elem_classes="status"):
            lb_date = html("Loading...")
            lb_btn = gr.Button("Refresh", elem_id="refresh", elem_classes="soft", min_width=0)
            html(f'Source: <a href="{ui.REPO_URL}/tree/leaderboard">leaderboard branch</a>', elem_classes="source")
        html(ui.board_tabs())
        lb_html = html("<p>Loading...</p>")
        lb_btn.click(lambda: leaderboard_view(force=True), None, [lb_date, lb_html])

    with gr.Column(elem_id="page-api", elem_classes="page"):
        html(ui.api_page(score_example(MODELS)))

    with gr.Column(elem_id="page-mcp", elem_classes="page"):
        html(ui.mcp_page())

    msg.submit(send, [room, msg], [chat, msg])
    send_btn.click(send, [room, msg], [chat, msg])
    for b in chips:
        b.click(quick, [room, b], chat)
    clear_btn.click(clear, room, chat)
    room.change(refresh, room, chat)
    gr.Timer(1.5).tick(refresh, room, chat)  # live sync between devices
    demo.load(on_load, None, [room, chat])
    demo.load(leaderboard_view, None, [lb_date, lb_html])


_password = os.environ.get("APP_PASSWORD")
_auth = (os.environ.get("APP_USER", "eren"), _password) if _password else None
_ui = dict(css=REPORT_CSS, head=ui.app_head(), footer_links=[], pwa=True,  # pwa: "Add to Home Screen" installs it like an app
           theme=gr.themes.Base(font=["Figtree", "system-ui", "sans-serif"], font_mono=["ui-monospace", "Menlo", "Consolas", "monospace"]),
           favicon_path=str(ASSETS / "favicon.png") if (ASSETS / "favicon.png").exists() else None)

# REST API + UI on one server (uvicorn app:app). The UI keeps its optional login; the API uses API_KEY.
_api = build_api(MODELS)
mount_mascot_chat(_api, ASSETS / "mascot-chat")  # before Gradio, which takes every other path
mount_mascot_pet(_api, ASSETS / "mascot-pet")
mount_mcp(_api, MODELS)
serve_touch_icon(_api, _logo)
app = gr.mount_gradio_app(_api, demo.queue(), path="/", auth=_auth, max_file_size="20mb", **_ui)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    if os.environ.get("QW_SHARE") == "1":  # temporary public link (e.g. from Colab); UI only
        demo.launch(server_name="0.0.0.0", server_port=port, share=True, auth=_auth, **_ui)
    else:
        import uvicorn

        uvicorn.run(app, host=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"), port=port)
