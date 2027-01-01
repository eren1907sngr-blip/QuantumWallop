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

import base64
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd

from src.api import build_api, mount_mascot_chat, mount_mascot_pet, serve_touch_icon
from src.app_core import MAX_MESSAGE_CHARS, RoomStore, load_models, respond_in_room
from src.leaderboard import dataset_report, fetch_leaderboard, leaderboard_markdown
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
LOGO_URI = ("data:image/png;base64," + base64.b64encode(_logo.read_bytes()).decode()) if _logo.exists() else ""

CSS = """
#brand {display: flex; align-items: center; gap: 14px;}
#brand img {width: 56px; height: 56px; border-radius: 14px;}
#brand h2 {margin: 0;}
.gradio-container {max-width: 860px !important; margin: auto;}
#chat {height: 62vh !important;}
@media (max-width: 640px) {
  #chat {height: 58vh !important;}
  .quick button {min-width: 0; font-size: 0.85rem;}
  .tab-container button {padding: 0 7px !important; font-size: 0.85rem !important;}
  #brand .long {display: none;}
}

.prose table {display: block; overflow-x: auto; contain: inline-size;}  /* wide tables scroll, not the page */
.wide {contain: inline-size;}  /* same for data previews: they may not widen the page on phones */
.qwr table {display: table !important; contain: none !important;}
.prose th, .prose td {overflow-wrap: normal; word-break: normal;}
""" + REPORT_CSS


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


def leaderboard_view(force: bool = False) -> str:
    """Leaderboard tab: the latest results published by the scheduled GitHub Action."""
    data = fetch_leaderboard(ttl=0 if force else 600)
    if data is None:
        return "Couldn't load the leaderboard right now. Try again in a minute."
    return leaderboard_markdown(data).replace("# QuantumWallop live leaderboard\n\n", "", 1)


def on_load(request: gr.Request):
    room = RoomStore.normalize(request.query_params.get("room", "main")) if request else "main"
    if not ROOMS.get(room):
        ROOMS.append(room, "assistant", respond_in_room(MODELS, ROOMS, room, "help"))
    return room, ROOMS.get(room)


with gr.Blocks(title="QuantumWallop") as demo:
    gr.HTML(f'''<div id="brand">{f'<img src="{LOGO_URI}" alt="QuantumWallop logo">' if LOGO_URI else ""}
<div><h2>QuantumWallop</h2><div>Hybrid quantum-classical fraud detection<span class="long"> · open this
page on your phone and laptop with the same room to chat on both</span>.</div></div></div>''')
    with gr.Tab("Chat"):
        with gr.Row():
            room = gr.Textbox(value="main", label="Room (same name on every device)", scale=3, min_width=150)
            clear_btn = gr.Button("Clear room", scale=1, min_width=90)
        chat = gr.Chatbot(elem_id="chat", buttons=["copy"], label="QuantumWallop", show_label=False)
        with gr.Row():
            msg = gr.Textbox(placeholder="Type a message, e.g. example fraud", show_label=False, scale=5,
                             autofocus=True)
            send_btn = gr.Button("Send", variant="primary", scale=1)
        with gr.Row(elem_classes="quick"):
            quick_btns = [gr.Button(t, size="sm") for t in
                          ("example fraud", "example normal", "random", "circuit", "info")
                          + (("use card", "use bitcoin") if "bitcoin" in MODELS else ())]
    with gr.Tab("Score CSV"):
        gr.Markdown(
            "Upload a CSV of transactions (up to " f"{MAX_ROWS:,}" " rows). Columns: the model's features by "
            "name (card model: " + ", ".join(raw_feature_names(MODELS["card"])[:3]) + ", ...), or just the "
            "numeric feature columns in order. Extra ID/label columns are kept. You get each row's fraud "
            "probability, risk level and top drivers.")
        with gr.Row():
            csv_in = gr.File(label="Transactions CSV", file_types=[".csv"], scale=3)
            model_pick = gr.Dropdown([(lm.label, k) for k, lm in MODELS.items()], value="card",
                                     label="Model", scale=2)
        score_btn = gr.Button("Score file", variant="primary")
        summary = gr.Markdown()
        csv_out = gr.File(label="Download scored CSV", visible=False)
        preview = gr.Dataframe(label="Highest-risk rows (top 50)", wrap=True, visible=False, elem_classes="wide")
        score_btn.click(score_file, [csv_in, model_pick], [preview, csv_out, summary])
        gr.Markdown(
            "### Your own columns\n"
            "The models above only know their own columns. To rank transactions from **your** system, add past ones "
            f"with a fraud label (0/1, up to {MAX_PILOT_ROWS:,} rows). A quantum model and gradient boosting train on "
            "them and put your new transactions in one review list, riskiest first. Numbers and repeating text (type, country, "
            "channel...) are used. Runs in memory; nothing is stored.")
        with gr.Row():
            hist_in = gr.File(label="Past transactions with labels (CSV)", file_types=[".csv"])
            new_in = gr.File(label="New transactions, same columns (CSV)", file_types=[".csv"])
        with gr.Row():
            rank_label = gr.Textbox(label="Label column (blank = auto: is_fraud, fraud, label...)")
            rank_time = gr.Textbox(label="Time column (blank = auto: timestamp, date, time...)")
        with gr.Row():
            rank_btn = gr.Button("Rank new transactions", variant="primary")
            rank_try_btn = gr.Button("Try it on sample data")
        rank_md = gr.Markdown()
        rank_out = gr.File(label="Download the review list (CSV)", visible=False)
        rank_preview = gr.Dataframe(label="First 50 to review", wrap=True, visible=False, elem_classes="wide")
        rank_btn.click(rank_files, [hist_in, new_in, rank_label, rank_time], [rank_preview, rank_out, rank_md])
        rank_try_btn.click(rank_sample, None, [rank_preview, rank_out, rank_md])
    with gr.Tab("Pilot"):
        gr.Markdown(
            "See what QuantumWallop would have caught on **your own** past transactions. Upload a CSV "
            f"(up to {MAX_PILOT_ROWS:,} rows) with a fraud label column (0/1). Numbers and repeating text (type, country, channel...) are used. With a "
            "time column, models train on the earlier rows and are tested on the later ones, the way it "
            "would work in production. You get how many known fraud cases land in the riskiest 1% of "
            "alerts, next to classical models on the same split. With an amount column you also see how much "
            "money those cases add up to. Runs in memory; nothing is stored.")
        with gr.Row():
            pilot_in = gr.File(label="Labelled transactions CSV", file_types=[".csv"], scale=3)
            with gr.Column(scale=2):
                pilot_label = gr.Textbox(label="Label column (blank = auto: is_fraud, fraud, label...)")
                pilot_time = gr.Textbox(label="Time column (blank = auto: timestamp, date, time...)")
                pilot_amount = gr.Textbox(label="Amount column (blank = auto: amount, amt...)")
        with gr.Row():
            pilot_btn = gr.Button("Run pilot", variant="primary")
        gr.Markdown("No file at hand? See a finished report on real public data, or run the synthetic sample:")
        with gr.Row():
            btc_btn = gr.Button("Real Bitcoin data")
            card_btn = gr.Button("Real card payments")
            try_btn = gr.Button("Try it on sample data")
            sample_btn = gr.Button("Download the sample CSV")
        sample_out = gr.File(label="Sample labelled history (synthetic)", visible=False)
        pilot_md = gr.Markdown()
        pilot_html_out = gr.HTML(apply_default_css=False)
        pilot_out = gr.File(label="Download the report (web page to share or print, and Markdown)", file_count="multiple")
        pilot_btn.click(pilot_report, [pilot_in, pilot_label, pilot_time, pilot_amount], [pilot_md, pilot_html_out, pilot_out])
        btc_btn.click(lambda: pilot_real_data("elliptic"), None, [pilot_md, pilot_html_out, pilot_out])
        card_btn.click(lambda: pilot_real_data("creditcard"), None, [pilot_md, pilot_html_out, pilot_out])
        try_btn.click(pilot_try_sample, None, [pilot_md, pilot_html_out, pilot_out])
        sample_btn.click(pilot_sample, None, sample_out)
    with gr.Tab("Leaderboard") as lb_tab:
        gr.Markdown("Every model, including the classical ones, re-trained and re-tested automatically every "
                    "day and after every code change. Same data split for all. Source: "
                    "[leaderboard branch](https://github.com/eren1907sngr-blip/QuantumWallop/tree/leaderboard).")
        lb_md = gr.Markdown("Loading...")
        lb_btn = gr.Button("Refresh", size="sm")
        lb_tab.select(leaderboard_view, None, lb_md)
        lb_btn.click(lambda: leaderboard_view(force=True), None, lb_md)
    with gr.Tab("API"):
        gr.Markdown(
            "Score transactions from your own systems over HTTP. Interactive docs: [/docs](/docs).\n\n"
            "```bash\ncurl -X POST $URL/api/score -H 'Content-Type: application/json' \\\n"
            "  -d '{\"model\": \"card\", \"transactions\": [[0.0, -1.36, ...]]}'\n```\n\n"
            "Each result has `fraud_probability`, `risk` (high / elevated / low) and `drivers`. "
            "`GET /api/models` lists the models and their input columns.\n\n"
            "`POST /api/rank` trains on your own labelled `history` and returns the review order of new "
            "`transactions`, for data with your own columns, numbers or text.\n\n"
            "**AI assistants (MCP).** Claude and other MCP clients can score, rank and run pilots here: add "
            "`$URL/mcp` as a custom connector, or run `claude mcp add --transport http quantumwallop $URL/mcp`.")
    gr.Markdown("<sub>Research demo, not financial advice · "
                "[GitHub](https://github.com/eren1907sngr-blip/QuantumWallop) · "
                "[Contact / feedback](https://github.com/eren1907sngr-blip/QuantumWallop/issues) · "
                "[Atmaca](https://atmaca.company)</sub>")

    msg.submit(send, [room, msg], [chat, msg])
    send_btn.click(send, [room, msg], [chat, msg])
    for b in quick_btns:
        b.click(quick, [room, b], chat)
    clear_btn.click(clear, room, chat)
    room.change(refresh, room, chat)
    gr.Timer(1.5).tick(refresh, room, chat)  # live sync between devices
    demo.load(on_load, None, [room, chat])


_password = os.environ.get("APP_PASSWORD")
_auth = (os.environ.get("APP_USER", "eren"), _password) if _password else None
_ui = dict(css=CSS, theme=gr.themes.Soft(), pwa=True,  # pwa: "Add to Home Screen" installs it like an app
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
