"""QuantumWallop app: chat with the hybrid quantum fraud model, score CSV files, or call the REST API.

Open the same URL (and the same room name) on every device; messages sync live between them.
The REST API (``src/api.py``) is served next to the UI: docs at ``/docs``, scoring at ``/api/score``.

    python app.py                         # local: http://localhost:7860
    QW_SHARE=1 python app.py              # temporary public link (e.g. from Colab) for your phone
    APP_PASSWORD=secret python app.py     # require a login (username: any of APP_USER, default "eren")

On Hugging Face Spaces this file is the entry point (see scripts/deploy_space.py).
"""

from __future__ import annotations

import base64
import os
import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd

from src.api import build_api
from src.app_core import MAX_MESSAGE_CHARS, RoomStore, load_models, respond_in_room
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
@media (max-width: 640px) { #chat {height: 58vh !important;} .quick button {min-width: 0; font-size: 0.85rem;} }
"""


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


def score_file(file, model_key: str):
    """Batch tab: score an uploaded CSV and return a preview, a downloadable CSV and a summary."""
    if file is None:
        return None, None, "Upload a CSV first."
    lm = MODELS.get(model_key, MODELS["card"])
    try:
        df = pd.read_csv(file if isinstance(file, str) else file.name, nrows=MAX_ROWS + 1)
        if len(df) > MAX_ROWS:
            return None, None, f"Please upload at most {MAX_ROWS} rows."
        out = score_frame(lm, df)
    except Exception as exc:  # bad file / wrong columns: show the reason in the UI
        return None, None, f"Couldn't score this file: {exc}"
    path = Path(tempfile.mkdtemp()) / "quantumwallop_scored.csv"
    out.to_csv(path, index=False)
    counts = out["risk"].value_counts()
    summary = (f"Scored **{len(out)}** transactions with the {lm.label} model: "
               f"🚨 {counts.get('high', 0)} high, ⚠️ {counts.get('elevated', 0)} elevated, "
               f"✅ {counts.get('low', 0)} low risk. Research demo, not financial advice.")
    result_cols = ["fraud_probability", "risk", "top_drivers"]
    id_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])][:2]
    preview = out.sort_values("fraud_probability", ascending=False).head(50)[id_cols + result_cols]
    return preview, str(path), summary


def on_load(request: gr.Request):
    room = RoomStore.normalize(request.query_params.get("room", "main")) if request else "main"
    if not ROOMS.get(room):
        ROOMS.append(room, "assistant", respond_in_room(MODELS, ROOMS, room, "help"))
    return room, ROOMS.get(room)


with gr.Blocks(title="QuantumWallop") as demo:
    gr.HTML(f'''<div id="brand">{f'<img src="{LOGO_URI}" alt="QuantumWallop logo">' if LOGO_URI else ""}
<div><h2>QuantumWallop</h2><div>Hybrid quantum-classical fraud detection · open this page on your
phone and laptop with the same room to chat on both.</div></div></div>''')
    with gr.Tab("Chat"):
        with gr.Row():
            room = gr.Textbox(value="main", label="Room (same name on every device)", scale=3)
            clear_btn = gr.Button("Clear room", scale=1)
        chat = gr.Chatbot(elem_id="chat", buttons=["copy"], label="QuantumWallop")
        with gr.Row():
            msg = gr.Textbox(placeholder="Type a message, e.g. example fraud", show_label=False, scale=5,
                             autofocus=True)
            send_btn = gr.Button("Send", variant="primary", scale=1)
        with gr.Row(elem_classes="quick"):
            quick_btns = [gr.Button(t, size="sm") for t in
                          ("example fraud", "example normal", "random", "circuit", "info")
                          + (("use card", "use bitcoin") if "bitcoin" in MODELS else ())]
    with gr.Tab("Score a CSV"):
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
        csv_out = gr.File(label="Download scored CSV")
        preview = gr.Dataframe(label="Highest-risk rows (top 50)", wrap=True)
        score_btn.click(score_file, [csv_in, model_pick], [preview, csv_out, summary])
    with gr.Tab("API"):
        gr.Markdown(
            "Score transactions from your own systems over HTTP. Interactive docs: [/docs](/docs).\n\n"
            "```bash\ncurl -X POST $URL/api/score -H 'Content-Type: application/json' \\\n"
            "  -d '{\"model\": \"card\", \"transactions\": [[0.0, -1.36, ...]]}'\n```\n\n"
            "Each result has `fraud_probability`, `risk` (high / elevated / low) and `drivers`. "
            "`GET /api/models` lists the models and their input columns.")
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
app = gr.mount_gradio_app(build_api(MODELS), demo.queue(), path="/", auth=_auth, max_file_size="20mb", **_ui)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    if os.environ.get("QW_SHARE") == "1":  # temporary public link (e.g. from Colab); UI only
        demo.launch(server_name="0.0.0.0", server_port=port, share=True, auth=_auth, **_ui)
    else:
        import uvicorn

        uvicorn.run(app, host=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"), port=port)
