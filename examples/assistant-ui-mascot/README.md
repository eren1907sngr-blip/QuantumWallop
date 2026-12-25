# QuantumWallop mascot for assistant-ui

A React chat built on [assistant-ui](https://github.com/assistant-ui/assistant-ui). It talks to a QuantumWallop server,
and the mascot acts out what the model is doing.

| Mascot | When |
|---|---|
| Scanning | the model is working on an answer |
| Fraud alert | the last answer was high risk |
| Thinking | the last answer was elevated risk |
| All clear | the last answer was low risk |
| Idle | nothing to react to |
| Sleeping | no activity for a minute; typing wakes it |

## Run it

```bash
cd examples/assistant-ui-mascot
npm install
npm run dev
```

It uses the public demo server, which can take about a minute to wake up. To use your own server, start it with
`uvicorn app:app --port 7860` from the repository root, then:

```bash
QUANTUMWALLOP_URL=http://localhost:7860 npm run dev
```

If that server sets `API_KEY`, pass the same value as `QUANTUMWALLOP_API_KEY`. The dev server adds it to requests, so it
does not reach the browser.

## The copy on the QuantumWallop server

The server also serves this chat at `/mascot/`, from the build committed in `assets/mascot-chat/` (its host installs
Python packages only). After changing the chat, run `npm run build:server` and commit the result; CI fails if the two
differ. The page is off when the server sets `APP_PASSWORD` or `API_KEY`, because it has no login. To host a build
anywhere else, put a proxy from `/api` to a QuantumWallop server in front of it.

## Use the mascot in your own assistant-ui app

Copy `src/mascot/` and render it anywhere inside `AssistantRuntimeProvider`:

```tsx
import { Mascot } from "./mascot/Mascot";
import { useMascotState } from "./mascot/useMascotState";

const ChatMascot = () => <Mascot state={useMascotState()} scale={2} />;
```

With any runtime it scans, idles and sleeps. For the alert, thinking and all-clear reactions, set `metadata.custom.risk`
on the assistant message to `"high"`, `"elevated"` or `"low"`, as `src/quantumwallop.ts` does. It looks best on a dark
background.

To redraw the artwork: `pip install pillow`, then `python scripts/draw_mascot.py out/` from the repository root and copy
`out/mascot_sprites.png` over `src/mascot/sprites.png`.

Research demo, not financial advice.
