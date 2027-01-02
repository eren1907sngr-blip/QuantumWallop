# QuantumWallop: project conventions

Hybrid quantum-classical neural network (PyTorch + PennyLane) for financial fraud detection.
Part of the Atmaca brand; project page https://quantumwallop.atmaca.company.

## Principles
- **Cloud-first.** Code runs in GitHub Codespaces / Google Colab / Kaggle. Datasets come from
  cloud loaders (OpenML via scikit-learn, Hugging Face `datasets`); never commit data or weights.
- **No hardcoded local paths.** Paths come from `config.yaml` / CLI flags; secrets from env vars
  (`HF_TOKEN`, `HF_REPO_ID`). Never commit tokens.
- **Weights go to Hugging Face Hub**, not git (`outputs/`, `*.pt` are gitignored).
- **License: Atmaca Protected Software License 2.0** (ATMACA-PSL-2.0, `LICENSE`, source-available, non-commercial). Don't call the project open
  source, and don't shorten the license to `APSL-2.0`: that id is Apple's. New third-party code goes into
  `THIRD_PARTY_NOTICES.md`.
- **Keep simulation cheap.** Defaults: `n_qubits=4`, `n_layers=2`, stratified subsample of 20k rows.

## Layout
- `src/config.py`: loads `config.yaml`; every key is also a `--flag`.
- `src/data.py`: cloud loading (OpenML, HF, Elliptic Bitcoin), stratified or temporal split, scaling, PCA to `n_qubits`.
- `src/model.py`: `HybridQNN` = Linear encoder -> tanh*pi/2 -> AngleEmbedding + VQC -> Linear head.
- `src/fast_circuit.py`: the default circuit (`default.qubit`, strong entangler, backprop) simulated in plain PyTorch, about 3x faster per training step; must match PennyLane (`test_fast_circuit_matches_pennylane`). Other devices still run in PennyLane.
- `src/train.py`: BCEWithLogitsLoss(pos_weight) + Adam, ROC-AUC / PR-AUC, checkpointing.
- `src/benchmark.py`: CPU vs GPU simulator timing (`--device` options).
- `src/cudaq_layer.py`: native CUDA-Q kernel (`device: cudaq.nvidia|cudaq.cpu`), parameter-shift autograd. Must stay the same circuit as `src/model.py` (`test_cudaq_matches_pennylane`), so checkpoints move between them.
- `src/federated.py` + `examples/federated-banks/`: two simulated banks train one model with NVIDIA FLARE (`nvflare` is optional); `job.py` compares alone / federated / pooled / boosting.
- `examples/cuml_baseline.py`: plain scikit-learn baselines, run on the GPU with `python -m cuml.accel`.
- `src/baselines.py`: logistic regression / MLP / XGBoost on the same splits; always report QNN results next to these.
- `app.py` + `src/app_core.py`: Gradio chat UI; rooms are shared in memory so phone + laptop see one conversation (`gr.Timer` polling). Loads the card + Bitcoin models from HF (`use bitcoin`/`use card` per room); verdicts list top-3 gradient×input drivers. Gradio 6 API (css/theme go to `launch()`).
- `src/app_pages.py` + `assets/app/`: the app's look (menu on the left, bottom bar on phones, one page per `#chat|score|pilot|leaderboard|api|mcp|mascot`; `data-address` shows the address the app is opened at), after Eren's pictures. `app.css` and `app.js` go into the page through `head=`, not `css=` (Gradio rewrites selectors there, except inside `@media`); font and pictures are inlined, so nothing extra is served. Always light. The greeting shows while a room is empty (`#talk:has(.message-row)`). Pixel art: `scripts/draw_app_art.py`.
- `src/cpu_limit.py`: `app.py` calls `limit_threads()` before any heavy import; too many threads on a 0.1-CPU server made training about 14x slower.
- Memory: the free server has 512 MB and the idle app takes about 360. `src/adam.py` replaces `torch.optim.Adam` in `src/pilot.py` (the stock optimizer loads PyTorch's compiler, about 75 MB); all training goes through one slot (`training_slot` / `TRAINING_LOCK` in `src/ranking.py`). The sample buttons show stored results from `src/samples.py` (`python -m src.samples` after changing pilot or ranking code).
- `src/scoring.py` (batch scoring: probability, risk, drivers; CSV frames) + `src/api.py` (FastAPI `/api/score`, `/api/models`, `/api/health`; optional `API_KEY`). `app.py` mounts Gradio on the FastAPI app (`uvicorn app:app`).
- `assets/api-docs/`: our page at `/docs` instead of Swagger (one HTML file, drawn from `/openapi.json`; endpoint docstrings, field descriptions and schema examples in `src/api.py` are its text, and the examples must work when sent; the score example is a held-out row of the loaded model). `scripts/draw_terminal.py` draws its computer.
- `src/mcp_server.py`: MCP tools for AI assistants over the same functions; `app.py` mounts them at `/mcp` (stateless Streamable HTTP, optional `API_KEY`), `python -m src.mcp_server` runs them over stdio, the only mode that may open file paths. `mcp` needs Python 3.11; without it the app runs without `/mcp`.
- `src/pilot.py`: pilot report on a prospect's own labelled CSV (train earlier rows, test later; QNN vs gradient boosting / LR; top-1% catch + precision; `combine_scores` merges QNN + boosting + random forest into one review list). App tab "Pilot". `src/pilot_html.py`: the same report as one self-contained HTML page + inline SVG catch curve (escape all text: column names are user input).
- `src/customer_history.py`: pilot + ranking compare each row with earlier rows of the same customer/card/merchant (past rows only, no labels), add time of day, and keep ID numbers and customer details (street, birth date) out of the features. `scripts/history_benchmark.py` measures it on simulated data, `scripts/bank_benchmark.py` tests the idea on real bank payments (FraudNLP, no license stated: never commit or train published models on it).
- `src/ranking.py`: `rank_new(history, new)` trains QNN ensemble + boosting + random forest on the caller's labelled history and ranks new rows as one list; Score CSV tab ("Your own columns") and `POST /api/rank` (one training at a time, 503 when busy).
- `src/text_columns.py`: `TextEncoder` turns repeating text columns (type, country, channel) into cross-fitted fraud log-odds for pilot + ranking; skips columns whose fraud counts look like chance, warns about values that give the label away.
- `src/leaderboard.py` + `.github/workflows/leaderboard.yml`: daily/on-push benchmark of all models on the pilot time split; publishes to the `leaderboard` branch, incl. a pilot report per dataset (Pilot tab: "Real Bitcoin data" / "Real card payments"); app tab + `GET /api/leaderboard` read it (`LEADERBOARD_URL` overrides).
- `src/metrics.py`: fraud caught at 0.5/1/5% alert rate (test metrics, baselines, model card, API); `risk_cutoffs` sets where "high" and "elevated" start, from validation scores at training time (stored in the checkpoint as `risk_levels`; `LoadedModel.risk()` applies them).
- `Dockerfile` + `.github/workflows/docker.yml`: scoring-server image at ghcr.io/eren1907sngr-blip/quantumwallop (on-prem pilots).
- `examples/private-pilot/`: Docker Compose setup that puts that image on a customer's Tailscale network (Serve, no open ports, Funnel off; `tests/test_private_pilot.py`). The public Render app does not use Tailscale.
- Hosting: the app is at https://app.quantumwallop.atmaca.company (Render custom domain, CNAME in Netlify DNS; quantumwallop.onrender.com still works). Render free tier via `render.yaml` + `requirements-app.txt` (CPU torch). `scripts/deploy_space.py` targets HF Spaces, which now need HF PRO for Gradio.
- `examples/cudaq_fraud_qnn.py`: standalone pure CUDA-Q + PyTorch version (upstream-example candidate for NVIDIA/cuda-quantum).
- `examples/assistant-ui-mascot/`: Vite + React chat on assistant-ui, talking to `POST /api/chat` (stateless; returns reply + risk + model). `src/mascot/` is the reusable part. An example only: the app has one chat (`#chat`), and `/mascot/` redirects to its Mascot page. The sprite sheet is drawn by `scripts/draw_mascot.py`.
- `assets/mascot-pet/`: the mascot as an installable full-screen page at `/pet/` (one HTML file, manifest, service worker; no build step). Sprites and icons come from `scripts/build_pet_assets.py`, outfits (suit/pajama x season) from `scripts/mascot_outfits.py`; raise `CACHE` in `sw.js` when files are renamed.
- `site/`: the public website (plain HTML/CSS/JS, no build step; live at https://quantumwallop.atmaca.company, Netlify project `quantumwallop`, uploaded by hand after a merge, `netlify.toml`; `assets/share.png` is the picture for shared links). The opening picture draws `site/assets/ranks.js`, real model rankings from `scripts/build_site_data.py`, which also writes `circuit.js` (one trained circuit that `site.js` simulates; must match `src/model.py`, `tests/test_site.py`) and `site/report.html` (its picture `assets/report.webp` is a screenshot); `scripts/draw_hero.py` draws the picture at the top, `assets/hero.png` (182x110; `opening()` in `site.js` reads its pixels), `scripts/draw_steps.py` writes the four steps of "How the circuit works" into `index.html`, `scripts/draw_facts.py` the two pictures below them, `scripts/draw_network.py` draws the pixel art `assets/network.png`; the coin and card icons, the four steps, the circuit demo, the chips and the private network are three.js scenes (`scripts/circuit3d/icons.js` and `steps.js` build their blocks from the SVGs in `index.html`, `main.js` is the demo, `chips.js` (a pass takes the measured seconds in `data-seconds`) and `network.js` share `stage.js`; `npm run build` writes `assets/scenes3d.js`, commit it), loaded when near, with the flat SVGs as fallback, steps and demo sharing one transaction through `site.js`; the footer uses the real Atmaca hawk (`assets/atmaca.png`) and the GitHub and Hugging Face marks; menu and buttons use HeroUI's CSS without React (`scripts/heroui` builds `assets/heroui.css`, commit both); the Bitcoin chart (own slider, tooltip) starts from `ranks.js` and then loads `first_hits` from the daily `leaderboard.json`, sentence included; without it the dated snapshot stays. The card payments chart (own slider, bars re-sort, tooltip) works the same way from `assets/cards.js` (`scripts/build_card_data.py` takes it from the published leaderboard); when you refresh it, update the bars and dates in `index.html` too.
- `src/push_to_hub.py`: uploads weights, config, metrics, auto-generated model card; `--license_only` (workflow `model-license.yml`) puts the current license on the published models; `--risk_levels_only` (`model-risk-levels.yml`) adds risk levels to the published card model without retraining.
- `notebooks/colab_quickstart.ipynb`: end-to-end Colab run.
- `tests/test_forward.py`: smoke tests (run before every commit).

## Coding standards
- Simulator backend is `model.device`; `diff_method: auto` = backprop on default.qubit, adjoint on lightning.*. GPU plugin (`pennylane-lightning-gpu`) stays out of requirements.txt (CUDA only). `cudaq` and `xgboost` are optional too: tests skip if missing.
- Python 3.10+, type hints on public functions, docstrings on modules/classes/functions.
- Checkpoints store plain tensors and dicts only (loadable with `torch.load(..., weights_only=True)`).
- Run `pytest -q` before pushing; tests use `--source synthetic` so they need no network.
- Outputs must carry the research / not-financial-advice disclaimer.

## Common commands
```bash
pip install -r requirements.txt
pytest -q
python -m src.train --source synthetic --epochs 2      # offline quick check
python -m src.train                                    # real OpenML credit-card fraud data
HF_TOKEN=... HF_REPO_ID=user/QuantumWallop python -m src.push_to_hub
```
