"""QuantumWallop chat app: talk to the hybrid quantum fraud model from your phone and laptop.

Open the same URL (and the same room name) on every device; messages sync live between them.

    python app.py                         # local: http://localhost:7860
    QW_SHARE=1 python app.py              # temporary public link (e.g. from Colab) for your phone
    APP_PASSWORD=secret python app.py     # require a login (username: any of APP_USER, default "eren")

On Hugging Face Spaces this file is the entry point (see scripts/deploy_space.py).
"""

from __future__ import annotations

import base64
import os
from pathlib import Path

import gradio as gr

from src.app_core import RoomStore, load_models, respond_in_room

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
    if text and text.strip():
        ROOMS.append(room, "user", text.strip())
        ROOMS.append(room, "assistant", respond_in_room(MODELS, ROOMS, room, text))
    return ROOMS.get(room), ""


def quick(room: str, text: str):
    return send(room, text)[0]


def refresh(room: str):
    return ROOMS.get(room)


def clear(room: str):
    ROOMS.clear(room)
    return []


def on_load(request: gr.Request):
    room = RoomStore.normalize(request.query_params.get("room", "main")) if request else "main"
    if not ROOMS.get(room):
        ROOMS.append(room, "assistant", respond_in_room(MODELS, ROOMS, room, "help"))
    return room, ROOMS.get(room)


with gr.Blocks(title="QuantumWallop") as demo:
    gr.HTML(f'''<div id="brand">{f'<img src="{LOGO_URI}" alt="QuantumWallop logo">' if LOGO_URI else ""}
<div><h2>QuantumWallop</h2><div>Hybrid quantum-classical fraud detection · open this page on your
phone and laptop with the same room to chat on both.</div></div></div>''')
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


if __name__ == "__main__":
    password = os.environ.get("APP_PASSWORD")
    auth = (os.environ.get("APP_USER", "eren"), password) if password else None
    demo.queue().launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("PORT", 7860)),
        share=os.environ.get("QW_SHARE") == "1",
        auth=auth,
        css=CSS,
        favicon_path=str(ASSETS / "favicon.png") if (ASSETS / "favicon.png").exists() else None,
        pwa=True,  # "Add to Home Screen" on your phone installs it like an app, with the logo
        theme=gr.themes.Soft(),
    )
