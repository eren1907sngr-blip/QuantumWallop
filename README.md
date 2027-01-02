<p align="center"><img src="assets/logo.png" alt="QuantumWallop logo" width="160"></p>

<h1 align="center">QuantumWallop</h1>

**Hybrid quantum-classical neural network for financial fraud detection (PyTorch + PennyLane).**

Part of the [Atmaca](https://atmaca.company) brand · Project page: https://quantumwallop.atmaca.company

QuantumWallop is a source-available research project that pairs a small classical neural network with a
**variational quantum circuit (VQC)** to flag fraudulent card payments and illicit Bitcoin transactions. It is built to run
**100% in the cloud**: datasets stream from OpenML / Hugging Face, training runs on free
Google Colab or GitHub Codespaces CPUs, and trained weights are published to the Hugging Face Hub.
Nothing has to be downloaded or stored on your own computer.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eren1907sngr-blip/QuantumWallop/blob/main/notebooks/colab_quickstart.ipynb)

**Try it:** [app.quantumwallop.atmaca.company](https://app.quantumwallop.atmaca.company) (phone or laptop): chat, score a CSV, run a
[pilot report](#pilot-report-try-it-on-your-own-history) on your own history, or see the
[live leaderboard](#live-leaderboard) ·
**Questions or collaboration:** [open an issue](https://github.com/eren1907sngr-blip/QuantumWallop/issues) or visit [atmaca.company](https://atmaca.company)

## Results at a glance

The [live leaderboard](https://github.com/eren1907sngr-blip/QuantumWallop/blob/leaderboard/LEADERBOARD.md) re-runs
every model daily on one shared time split. The tables below are the tuned 8-qubit runs.

Bitcoin transactions ([Elliptic dataset](#crypto-fraud-elliptic-bitcoin-transactions)): all 46,564 labelled
transactions, trained on time steps 1 to 34 and tested on 35 to 49 (16,670 transactions the model never saw).
QNN: 8 qubits, 4 layers, 15 epochs, `--lr 0.002 --pos_weight_exponent 0.5`, CPU simulation. Mean over seeds 42, 1, 2,
range in brackets. The model on [Hugging Face](https://huggingface.co/EroSngr1907/QuantumWallop-Elliptic) now uses the
[data re-uploading](#data-re-uploading---reupload-true) circuit (seed 42, retrained 2027-01-02): test PR-AUC 0.674, ROC-AUC 0.880, and it
catches 15.2% of illicit transactions in its top 1% of alerts (~99% precision).

| Model | Test ROC-AUC | Test PR-AUC |
|---|---|---|
| XGBoost | 0.944 (0.940 to 0.947) | 0.807 (0.804 to 0.811) |
| **HybridQNN (8 qubits)** | **0.878 (0.866 to 0.897)** | **0.584 (0.474 to 0.676)** |
| MLP (8 hidden) | 0.880 (0.873 to 0.887) | 0.359 (0.285 to 0.407) |
| Logistic regression | 0.881 (0.876 to 0.888) | 0.295 (0.275 to 0.330) |

On crypto fraud the quantum model beats a classical network of the same width and logistic regression by a wide
margin on PR-AUC (the metric that matters for rare fraud), but not XGBoost. We report that honestly; the next step
is larger circuits on NVIDIA GPUs.

**What a fraud team would see.** Analysts can only review a small share of transactions. If they review the
riskiest **1%** of the Bitcoin test set (167 transactions), this is the share of all illicit transactions they catch
(re-run of the same settings, seeds 42, 1, 2; with 6.5% of test transactions illicit, 15.4% is the most any model can
catch in 1%):

| Model | Illicit caught in top 1% | Precision of those alerts |
|---|---|---|
| XGBoost | 15.4% (all three seeds) | 100% |
| **HybridQNN (8 qubits)** | **13.9% (13.1 to 14.4)** | **~90%** |
| Logistic regression | 4.2% (3.1 to 6.3) | ~28% |
| MLP (8 hidden) | 2.8% (0.2 to 5.5) | ~18% |

About 9 in 10 of the quantum model's top alerts are truly illicit, against fewer than 2 in 10 for a classical
network of the same size.

**On an NVIDIA T4 GPU, the CUDA-Q version of the circuit runs about 360x faster than on CPU** at 16 to 20 qubits
([benchmark](#measured-on-an-nvidia-t4-free-google-colab)).

Credit-card transactions ([OpenML `creditcard`](https://www.openml.org/d/1597)), all 284,807 rows, all 29 features,
stratified split (test = 42,722 rows, ~74 frauds). Mean over seeds 42, 1, 2 (each a different split), range in brackets.
QNN: 8 qubits, 4 layers, 15 epochs, `--lr 0.002 --pos_weight_exponent 0.5`; the MLP baseline has 8 hidden units to match.
Trained in GitHub Actions; the seed-42 model is on [Hugging Face](https://huggingface.co/EroSngr1907/QuantumWallop).

| Model | Test ROC-AUC | Test PR-AUC |
|---|---|---|
| XGBoost | 0.976 (0.976 to 0.977) | 0.861 (0.840 to 0.891) |
| MLP (8 hidden) | 0.971 (0.958 to 0.987) | 0.837 (0.806 to 0.880) |
| **HybridQNN (8 qubits)** | **0.975 (0.965 to 0.985)** | **0.781 (0.770 to 0.802)** |
| Logistic regression | 0.979 (0.963 to 0.990) | 0.730 (0.639 to 0.787) |

Reviewing the riskiest 1% of card transactions (427 alerts) catches, on average over the same three seeds
(re-run): XGBoost 89.6%, **HybridQNN 89.2%**, MLP 87.8%, logistic regression 87.8% of all fraud. At this operating
point the quantum model is level with XGBoost.

On card fraud the quantum model beats logistic regression on PR-AUC but is still behind the MLP and XGBoost.
Stabler training mattered most: a lower learning rate and square-root class weighting lifted QNN PR-AUC from 0.64
(4 qubits, `lr 0.01`, full class weight) to 0.78.

## Architecture

```mermaid
flowchart LR
    A[Cloud dataset<br/>OpenML / HF datasets] --> B[Stratified split<br/>StandardScaler]
    B --> C[PCA to n_qubits<br/>or learned bottleneck]
    C --> D[Linear encoder<br/>in_features to n_qubits]
    D --> E[tanh x pi/2<br/>angle scaling]
    E --> F[AngleEmbedding]
    F --> G[StronglyEntanglingLayers<br/>x n_layers]
    G --> H[Pauli-Z expectations<br/>per qubit]
    H --> I[Linear head<br/>n_qubits to 1 logit]
    I --> J[BCEWithLogitsLoss<br/>pos_weight]
```

```
             classical                      quantum (PennyLane default.qubit)             classical
 ┌──────────────────────────┐   ┌───────────────────────────────────────────────────┐   ┌────────────┐
 │ x ──► Linear ──► tanh·π/2│──►│ q0: ─RY(θ0)─╭StronglyEntangling─┤ ⟨Z⟩               │──►│ Linear ──► │──► logit
 │   (in → n_qubits)        │   │ q1: ─RY(θ1)─├    Layers (×2)    ┤ ⟨Z⟩               │   │ (4 → 1)    │
 │                          │   │ q2: ─RY(θ2)─├                   ┤ ⟨Z⟩               │   │            │
 │                          │   │ q3: ─RY(θ3)─╰                   ┤ ⟨Z⟩               │   │            │
 └──────────────────────────┘   └───────────────────────────────────────────────────┘   └────────────┘
```

Gradients flow end-to-end through classical and quantum parameters (PennyLane `TorchLayer`, backprop).

## Quickstart

### Google Colab
Click the badge above, then **Runtime → Run all**. Add `HF_TOKEN` (and optionally `HF_REPO_ID`) under
Colab's 🔑 Secrets to publish the trained model.

### GitHub Codespaces / any cloud shell
```bash
pip install -r requirements.txt
pytest -q                                            # smoke tests (offline, synthetic data)
python -m src.train                                  # OpenML credit-card fraud, defaults from config.yaml
python -m src.train --n_qubits 6 --n_layers 3 --epochs 10   # any config key is a CLI flag

export HF_TOKEN=hf_xxx                               # write token, never commit it
export HF_REPO_ID=your-user/QuantumWallop
python -m src.push_to_hub
```

### GitHub Actions (no machine of your own)
**Actions → Train and publish to Hugging Face → Run workflow** trains on the credit-card or Elliptic data,
runs the classical baselines on the same split, shows the scoreboard in the run summary and uploads
weights + model card (with the baseline table) to the Hub. Needs the `HF_TOKEN` repository secret.

## Chat app (phone + laptop)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/eren1907sngr-blip/QuantumWallop)

One click hosts the app for free on [Render](https://render.com) (`render.yaml`); it redeploys on every push.
Free instances sleep when idle and take about a minute to wake up; the `Keep chat app awake` workflow
(`.github/workflows/keep-awake.yml`) asks GitHub to ping the app every 10 minutes, but GitHub often runs it only every
few hours, so the first visitor may still wait.


`app.py` is a mobile-friendly chat UI (Gradio). Open it on several devices with the same **room** name and
they share one live conversation. On your phone, use "Add to Home Screen" to install it like an app with the QuantumWallop icon. Ask for `example fraud`, `example normal`, `random`, paste your own feature
values, or ask for the `circuit` and `info`.

```bash
pip install -r requirements.txt
python app.py                                  # http://localhost:7860
QW_SHARE=1 python app.py                       # temporary public link to open on your phone
APP_PASSWORD=secret python app.py              # optional login
HF_TOKEN=... HF_SPACE_ID=you/QuantumWallop python scripts/deploy_space.py   # HF Space (needs HF PRO)
```

The app loads weights from `QW_CHECKPOINT` (default `outputs/model.pt`), else the Hub repo in `HF_REPO_ID`
(default: the published [EroSngr1907/QuantumWallop](https://huggingface.co/EroSngr1907/QuantumWallop) model). If the
Hub can't be reached, or `HF_REPO_ID=demo`, it trains a small demo model on synthetic data at startup.
It also loads the Bitcoin model ([EroSngr1907/QuantumWallop-Elliptic](https://huggingface.co/EroSngr1907/QuantumWallop-Elliptic),
override with `HF_REPO_ID_BITCOIN`, or `none` to skip). In chat, `use bitcoin` / `use card` switches the room's model,
and every verdict lists the three features that pushed the score most (gradient × input). Open `…?room=eren` to jump straight into a room.

### Batch scoring and REST API

The app has a **Score CSV** tab: upload up to 5,000 transactions and download them back with
`fraud_probability`, `risk` (high / elevated / low) and `top_drivers` columns. The same scoring is
available over HTTP, served next to the UI (interactive docs at `/docs`):

```python
import requests

URL = "https://app.quantumwallop.atmaca.company"
features = requests.get(f"{URL}/api/models").json()["models"]["card"]["features"]  # Time, V1..V28, Amount
tx = dict.fromkeys(features, 0.0) | {"V14": -8.0, "Amount": 1.0}
r = requests.post(f"{URL}/api/score", json={"model": "card", "transactions": [tx]})
print(r.json()["results"][0])   # {"fraud_probability": ..., "risk": ..., "drivers": [...]}
```

`risk` is `high`, `elevated` or `low`. Fraud is rare, so a score of 0.05 can already be among the riskiest 5%; the levels
therefore start where past transactions say they should, measured on validation data when the model is trained:
`elevated` is the riskiest 5% (more where fraud is more common) and never starts later than 0.4. `/api/models` lists the
exact `risk_cutoffs`. About one card fraud in ten still looks like a normal payment to the model and is rated `low`.

Transactions can be lists of raw values (in the order `/api/models` gives) or `{feature: value}` objects.
Set `API_KEY` on the server to require an `X-API-Key` header. Run locally with `python app.py` or
`uvicorn app:app`.

**Your own columns.** The published models only accept their own columns. To rank transactions from another system,
send labelled history with them: the QNN ensemble, gradient boosting and a random forest train on it and return one review order
(`review_rank`, 1 = review first), in the "Your own columns" part of the Score CSV tab or over HTTP:

```python
r = requests.post(f"{URL}/api/rank", json={"history": past, "transactions": new})  # lists of {column: value}
print(r.json()["results"][0])   # {"review_rank": ..., "quantum_score": ..., "boosting_score": ..., "forest_score": ...}
```

`history` needs a 0/1 label column and at least 10 fraud cases (up to 50,000 rows); `transactions` takes up to 5,000.
Training happens inside the request and one at a time, so a busy server answers 503. The scores are not
probabilities. In Python: `src.ranking.rank_new(history_df, new_df)`.

### Use it from Claude (MCP server)

The app is also an [MCP](https://modelcontextprotocol.io) server, so Claude and other AI assistants can use the models
as tools. Nothing to install:

- The app's [MCP page](https://app.quantumwallop.atmaca.company/#mcp) has both with copy buttons.
- **Claude app or claude.ai:** Settings → Connectors → Add custom connector, URL `https://app.quantumwallop.atmaca.company/mcp`.
- **Claude Code:** `claude mcp add --transport http quantumwallop https://app.quantumwallop.atmaca.company/mcp`

Then ask, for example, "score a real fraud example with QuantumWallop", "which model is best on Bitcoin data, quantum or
classical?" or "rank these new transactions using this labelled history" with your CSV text.

| Tool | What it does |
|---|---|
| `quantumwallop_list_models` | Models, input columns, test results |
| `quantumwallop_score_example` | Scores a held-out transaction whose true label is known |
| `quantumwallop_score_transactions` | Scores rows that have a published model's columns |
| `quantumwallop_rank_transactions` | Trains on your labelled history, returns the review order of new rows |
| `quantumwallop_run_pilot` | Pilot report on your past transactions, or the finished one on public data |
| `quantumwallop_get_leaderboard` | Latest benchmark of quantum and classical models |

All tools are read-only and store nothing, but what you send goes through the AI assistant and the public demo server:
use made-up or public data there. To keep the scoring on your own machine, and to point at CSV files instead of pasting
them, run the server locally from a clone of this repo (Python 3.11+); the assistant still sees the results:

```bash
claude mcp add quantumwallop --env PYTHONPATH=$PWD -- python -m src.mcp_server
```

On your own server, `API_KEY` protects `/mcp` too (`Authorization: Bearer <key>` or `X-API-Key`).

### Pilot report (try it on your own history)

The **Pilot** tab answers a fraud team's first question before any integration: "what would this
have caught on our data?" Upload past transactions (up to 50,000 rows) with a 0/1 fraud
label. Numbers and [repeating text](#text-columns) (transaction type, country, channel...) are both used. With a time column the models train on the earliest 70% and are tested on the latest 30%, as in
production. The report shows how many known fraud cases land in the riskiest 1% and 5%, the share of
alerts that were fraud, and PR-AUC, for the QNN, gradient boosting, a random forest, logistic regression and a
combined list on the same split. Customer and card columns are used to compare each payment with the
[customer's own history](#customer-history). Nothing is stored. A chart shows how much fraud each model catches as the team
reviews more transactions, and the report downloads as a single web page you can forward or print to PDF.
With an amount column it also adds up the money: how much of the total
fraud amount sits in the riskiest 1%. No data at hand? **Real Bitcoin data** and **Real card payments** open the finished report on the public
datasets, refreshed with every leaderboard run; **Try it on sample data** trains on a synthetic sample.
In Python: `src.pilot.run_pilot(df)`, then `src.pilot_html.report_html(result)`.

The pilot QNN is an **ensemble of five 4-qubit re-uploading QNNs** whose probabilities are averaged. Single
QNN runs vary a lot (104 to 139 of 140 possible catches on the Elliptic test period across 5 seeds); the
average is stable. The ensemble was chosen on a validation period (the last 20% of the training time),
where it lifted PR-AUC from 0.68 to 0.92, and only then run once on the test period.

On the public Elliptic data (46,564 transactions, time split, 21 s on CPU):

| Model | Illicit caught in top 1% (140 alerts) | Alerts that were illicit | Caught in top 5% | PR-AUC |
|---|---|---|---|---|
| **QNN, ensemble of 5** | **140 of 879 (the maximum)** | **100%** | 59.0% | 0.675 |
| Gradient boosting | 140 of 879 | 100% | 67.1% | 0.760 |
| Single QNN (one seed) | 132 of 879 | 94% | 53.7% | 0.628 |
| Logistic regression | 84 of 879 | 60% | 44.0% | 0.440 |

At the 1% alert budget the quantum ensemble now ties gradient boosting at the ceiling: no model can do
better there. Gradient boosting still ranks better deeper in the list (top 5%, PR-AUC).

#### Customer history

A single payment often looks normal; fraud shows when it is compared with what the same customer did before. When an
export has a time column and a column that names a customer, card, account, device or merchant, each payment also gets:
how many earlier payments that customer made, how recent they were, and how the amount compares with the customer's usual
and highest amount (`src/customer_history.py`). Only earlier rows are used. Time of day is added when the times have one.

Card numbers and zip codes are no longer read as quantities, and details that only tell customers apart (street, birth
date, home coordinates) are left out. Before, the models learned by heart who had been defrauded once.

Effect on two public **simulated** datasets that name their customers, the combined list, riskiest 1% reviewed. Settings
were chosen on other customers than the ones counted here:

| Fraud cases caught | Before | Now |
|---|---|---|
| Sparkov card payments, 6 groups of customers, 599 frauds in the test periods | 61 (10%) | **450 (75%)** |
| BankSim payments, 4 groups of customers, 665 frauds (at most 600 fit in the top 1%) | 506 | **520** |

Random forest or gradient boosting alone does about as well as the combined list here, and better on PR-AUC; the gain
comes from the new signals, not from the quantum part. Simulated fraud is easier to spot than real fraud, so expect less
on real data. The two real public datasets have no customer column: there the number caught in the top 1% did not change
(96 of 108 on card payments, 140 of 140 on Elliptic), and PR-AUC of the combined list went from 0.734 to 0.795 and from
0.741 to 0.746 by adding the forest and calmer boosting settings.

**On real bank payments.** [FraudNLP](https://github.com/pboulieris/FraudNLP) holds 105,303 online and mobile banking
payments of a European bank from 2020, 101 of them confirmed fraud
([Boulieris et al., Machine Learning, 2023](https://link.springer.com/article/10.1007/s10994-023-06354-5)). It has no
customer column, but its authors had the customers and give four comparisons per payment: how usual the device, address,
app and receiver are for that customer. So this tests the idea, not our own signals. Combined list, same models and
settings, with and without those four columns:

| | Without the customer comparison | With it |
|---|---|---|
| All payments: fraud caught in the riskiest 1% (5 random splits, 150 chances) | 104 (69%) | **122 (81%)** |
| Only the first 2,826 payments, where all fraud sits: PR-AUC (10 random splits) | 0.491 | **0.597** |

The file lists all fraud in its first 2,826 rows, and normal payments there differ a little from the rest, so the second
row checks that the gain is not just that. Sorting by amount alone catches 92 of the 150. Gradient boosting alone gains as
much (101 to 124), the quantum model alone goes from 90 to 105. There is no date column, so the splits are random, not by
time, and the 101 frauds repeat across splits. The dataset states no license: `scripts/bank_benchmark.py` reads your own
copy, and nothing from it is stored here or used in the published models.

#### Text columns

Payment exports say a lot in words. Each text column becomes one number per row: the smoothed fraud rate its value
had in the earlier rows (`src/text_columns.py`), learned on other rows than the one being encoded so a rare value
cannot reveal its own label. Columns whose values hardly repeat (names, card numbers) or whose fraud counts look
like chance are left out and listed in the report. If one value is almost always fraud, such as `status = reversed`,
the report warns that it may have been filled in after the fraud was found.

Effect of using the `type` column (measured in December 2026, when the combined list had no random forest) on two public samples of PaySim, a **simulated** mobile-money log (about 100,000
rows each, time split, average of 4 seeds, riskiest 1% reviewed):

| Fraud cases caught | [Sample A](https://huggingface.co/datasets/Lakshya3666/fraud-detection-eda) (of 80), numbers only | with text | [Sample B](https://huggingface.co/datasets/hamza08456098/FraudData) (of 71), numbers only | with text |
|---|---|---|---|---|
| Combined list | 59.5 | **72.8** | 53.8 | **59.2** |
| Gradient boosting | 63.5 | 74.2 | 56.8 | 62.2 |
| QNN, ensemble of 5 | 36.8 | 36.0 | 31.0 | 48.5 |

On this data gradient boosting alone is ahead of the combined list and far ahead of the QNN. On other small synthetic
exports whose text says little about fraud, the results stay about the same.

#### Combined list: quantum + boosting + forest

The report also merges the rankings of the QNN, gradient boosting and a random forest into one review list (geometric mean of each transaction's position
in every list, `src.pilot.combine_scores`). The numbers below are from December 2026, before the forest was added. On the real card data (284,807 payments, time split) this closes
the gap in the **amount** of fraud caught. Average of 4 seeds, reviewing the riskiest 1% of the latest 30%:

| Card payments, top 1% | Fraud cases caught (of 108) | Fraud amount caught | PR-AUC |
|---|---|---|---|
| **Combined (quantum + gradient boosting)** | **95.5** | **88.8%** | 0.772 |
| Gradient boosting | 94.3 | 88.7% | 0.778 |
| QNN, ensemble of 5 | 92.8 | 82.9% | 0.737 |
| Logistic regression | 93.0 | 83.0% | 0.807 |

On Elliptic the combined list also catches 140 of 140 at the top 1%, with PR-AUC 0.754 (gradient boosting 0.770).

How to read this: it is a tie on amount, not a win. The QNN-to-boosting gap comes down to two payments
(358 and 634) out of 108 frauds, so differences this small are within noise. The blend was chosen on two
earlier periods of the training time (amount caught 63.8% on average, against 61.8% for the QNN and 51.8% for
gradient boosting) and then run on the test period. The gain is not specific to quantum on this data:
gradient boosting + logistic regression catches a similar number of cases (95.3), though it falls to 129 of
140 on Elliptic. Changing the QNN itself (6 qubits, 3 layers, longer training, log-scaled inputs,
amount-weighted loss) gave no reliable gain.

### Live leaderboard

Every model, quantum and classical, is re-trained and re-tested on the same time split **every day and
after every code change** by the [Leaderboard workflow](.github/workflows/leaderboard.yml): Bitcoin
(Elliptic), credit card and a synthetic sample. The ranking (fraud caught in the riskiest 1%, then PR-AUC;
with the share of the fraud amount where the data has amounts)
is published to the [`leaderboard` branch](https://github.com/eren1907sngr-blip/QuantumWallop/tree/leaderboard)
(`LEADERBOARD.md`, `leaderboard.json`, and `history.jsonl` with one line per run). The app's
**Leaderboard** tab and `GET /api/leaderboard` read it from there, so they update without a redeploy.
Run it yourself: `python -m src.leaderboard --datasets elliptic synthetic`.

### Run it on your own servers (Docker)

For pilots where transaction data must stay in-house, the same server ships as a container image:

```bash
docker run -p 7860:7860 -e API_KEY=change-me ghcr.io/eren1907sngr-blip/quantumwallop:latest
# air-gapped: mount your own checkpoint, nothing is downloaded
docker run -p 7860:7860 -v $PWD/model.pt:/models/model.pt -e QW_CHECKPOINT=/models/model.pt \
           -e HF_REPO_ID_BITCOIN=none ghcr.io/eren1907sngr-blip/quantumwallop:latest
```

Running it for a company, a pilot included, needs written permission from Atmaca ([license](#license)).

The image is built and published by `.github/workflows/docker.yml` on every push to `main`.

To let a team use it without opening a port, run it on a private Tailscale network:
[`examples/private-pilot/`](examples/private-pilot/).

### Metrics a fraud team cares about

Besides ROC-AUC and PR-AUC, training and `src.baselines` report **fraud caught at a fixed alert rate**:
the share of all fraud found when analysts review only the riskiest 0.5%, 1% or 5% of transactions.
It appears in `metrics.json`, the model card (next to the classical baselines), `/api/models` and
the chat's `info`.

## GPU acceleration (same code, different target)

The quantum layer runs on any of three PennyLane simulators, chosen with `--device`:

| Device | Hardware | Gradients |
|---|---|---|
| `default.qubit` (default) | CPU, pure Python/PyTorch | backprop |
| `lightning.qubit` | CPU, C++ statevector | adjoint |
| `lightning.gpu` | NVIDIA GPU via cuStateVec | adjoint |
| `cudaq.nvidia` | NVIDIA GPU, native **CUDA-Q** kernel (`cudaq.set_target("nvidia")`) | parameter-shift |
| `cudaq.cpu` | CPU, native CUDA-Q kernel (`qpp-cpu`) | parameter-shift |

```bash
pip install pennylane-lightning-gpu custatevec-cu12        # on a CUDA machine / Colab GPU runtime
python -m src.benchmark --qubits 4 8 12 16 20              # CPU vs GPU timings -> outputs/benchmark.{csv,png}
python -m src.train --device lightning.gpu --n_qubits 8 --n_layers 3

pip install cudaq                                         # NVIDIA CUDA-Q (Linux)
python -m src.benchmark --forward_only --batch 1 --qubits 16 20 24 28 --devices cudaq.cpu cudaq.nvidia
python -m src.train --device cudaq.nvidia
```

The CUDA-Q version of the circuit lives in [`src/cudaq_layer.py`](src/cudaq_layer.py): a native `@cudaq.kernel`
wrapped in a PyTorch `autograd.Function` with exact parameter-shift gradients. It is the same circuit as the PennyLane
one, including `--entangler basic` and `--reupload true`, so a model trained on one runs on the other.

### Measured on an NVIDIA T4 (free Google Colab)

![CPU vs NVIDIA T4 GPU benchmark](assets/benchmark_t4.png)

Seconds per call for the QuantumWallop circuit (`StronglyEntanglingLayers` x 2), Colab T4 runtime, December 2026.
CPU = Colab's 2-vCPU host; CPU devices were capped at 16 qubits (and `cudaq.cpu` at 20) because they get very slow.

| Qubits | `default.qubit` CPU | `lightning.qubit` CPU | `lightning.gpu` T4 | `cudaq.cpu` CPU | `cudaq.nvidia` T4 |
|---|---|---|---|---|---|
| | *training step, batch 32* | | | *inference, batch 1* | |
| 4 | 0.017 | 0.210 | 0.609 | - | - |
| 8 | 0.039 | 0.398 | 1.399 | - | - |
| 12 | 0.317 | 0.718 | 1.794 | - | 0.005 |
| 16 | 7.969 | 11.204 | **3.751** | 4.695 | **0.013** |
| 20 | - | - | 30.48 | 122.4 | **0.342** |
| 22 | - | - | 130.8 | - | - |
| 24 | - | - | - | - | 7.438 |

- **CUDA-Q on the GPU is about 360x faster than CUDA-Q on the CPU** at 16 and 20 qubits (4.69 s vs 0.013 s, 122 s vs 0.34 s).
- For training, `lightning.gpu` beats the best CPU simulator from 16 qubits (2.1x faster than `default.qubit`) and
  keeps going to 22 qubits; below 16 qubits GPU launch overhead makes the CPU faster.
- The 8-qubit production model trains fastest on CPU `default.qubit`, which is why the cloud training workflow uses it.

Reproduce: `python -m src.benchmark --qubits 4 8 12 16 20 22 --devices lightning.gpu lightning.qubit default.qubit --max_cpu_qubits 16`
and `python -m src.benchmark --forward_only --batch 1 --qubits 12 16 20 24 --devices cudaq.nvidia cudaq.cpu --max_cpu_qubits 20`.

## Data

By default the [OpenML `creditcard` dataset](https://www.openml.org/d/1597) (284,807 European card
transactions, ~0.17% fraud, PCA-anonymised features `V1..V28` plus `Time`, `Amount`) is fetched with
`sklearn.datasets.fetch_openml`. A stratified subsample (`max_samples`, default 20,000) keeps quantum
simulation fast. Use `--source hf --hf_dataset <id> --label_column <col>` for a Hugging Face dataset, or
`--source synthetic` for an offline imbalanced stand-in.

### Crypto fraud: Elliptic Bitcoin transactions

`--source elliptic` trains on the [Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
of Bitcoin transactions (203,769 transactions over 49 time steps, 166 anonymised features; about 46k are
labelled, ~10% of those illicit: scams, ransomware, dark markets). The CSVs are downloaded once from the
PyTorch Geometric mirror and cached in `$QW_CACHE_DIR` (default `~/.cache/quantumwallop`).

Use the temporal split from the Elliptic paper: train on time steps 1 to 34, test on 35 to 49. A random
split leaks future patterns into training and makes every model look better than it is.

```bash
python -m src.train     --source elliptic --split temporal --epochs 5
python -m src.baselines --source elliptic --split temporal
```

Results are in [Results at a glance](#results-at-a-glance). The tuned run:

```bash
python -m src.train --source elliptic --split temporal --reduction none --max_samples 0 \
  --n_qubits 8 --n_layers 4 --epochs 15 --lr 0.002 --pos_weight_exponent 0.5
```

With `--reduction pca` (4 PCA features for every model) all scores drop sharply (QNN PR-AUC 0.18, XGBoost 0.23).

### Data re-uploading (`--reupload true`)

Re-encoding the features before every variational layer makes the circuit a richer function of its
input. Same tuned settings, 3 seeds each (42 / 1 / 2), measured on GitHub Actions CPUs:

| Dataset | Circuit | QNN PR-AUC (mean) | Fraud caught, top 1% (mean) |
|---|---|---|---|
| Elliptic Bitcoin | plain | 0.621 (0.590 / 0.596 / 0.676) | 13.9% (~90% of alerts are illicit) |
| Elliptic Bitcoin | **re-uploading** | **0.657** (0.677 / 0.654 / 0.640) | **15.2%** of a 15.4% ceiling (~99% of alerts illicit) |
| Credit card | plain | 0.783 (seeds range 0.771 to 0.802) | 89.2% |
| Credit card | re-uploading | 0.769 (0.751 / 0.759 / 0.796) | 88.3% |

On the Bitcoin data re-uploading closes most of the gap to XGBoost (top-1% catch 15.2% vs 15.4%). On
the card data it does not help, so the plain circuit stays the default there. Classical baselines are
unchanged (XGBoost card PR-AUC 0.84 to 0.89, top 1% 87.8% to 91.9%).

Training is not bit-for-bit reproducible on CPU threads: the seed-42 re-uploading model scored PR-AUC 0.677,
0.625 and 0.674 in three trainings (top 1%: 15.3%, 14.2%, 15.2%); the last one is published.
Treat single runs as noisy and compare means.

The Elliptic data is provided by Elliptic for research use; check its licence before any commercial use.

## Configuration

All defaults live in [`config.yaml`](config.yaml):

| Key | Default | Meaning |
|---|---|---|
| `n_qubits` | 4 | qubits = PCA components = encoder width |
| `n_layers` | 2 | variational layers |
| `device` | `default.qubit` | simulator: `default.qubit`, `lightning.qubit`, `lightning.gpu`, `cudaq.nvidia`, `cudaq.cpu` |
| `entangler` | `strong` | `strong` (StronglyEntanglingLayers) or `basic` (BasicEntanglerLayers) |
| `reupload` | `false` | `true` = data re-uploading: the features are re-encoded before every variational layer (PennyLane devices) |
| `reduction` | `pca` | `pca`, or `none` to let the encoder learn the bottleneck |
| `source` | `openml` | `openml`, `hf`, `elliptic` (Bitcoin), `synthetic` |
| `split` | `stratified` | `stratified`, or `temporal` (test = rows with `time_step >= temporal_cutoff`) |
| `epochs`, `batch_size`, `lr` | 5, 128, 0.01 | Adam training |
| `pos_weight_exponent` | 1.0 | fraud loss weight = (negatives/positives) ** this; 0.5 (sqrt) trains more stably |

## Project layout

```
src/
  config.py        config.yaml + CLI overrides
  data.py          cloud loading (OpenML, HF, Elliptic), stratified or temporal split, scaling, PCA
  model.py         HybridQNN (encoder → VQC → head)
  train.py         training loop, ROC-AUC / PR-AUC / fraud caught at alert rate, checkpoints
  metrics.py       fraud caught when reviewing the riskiest 0.5% / 1% / 5%
  baselines.py     classical baselines on the same splits
  push_to_hub.py   uploads weights, config and model card to Hugging Face
  benchmark.py     CPU vs GPU simulator benchmark
  federated.py     bank split and local training for federated runs
  cudaq_layer.py   native NVIDIA CUDA-Q circuit + PyTorch autograd
  app_core.py      chat logic, model loading, shared rooms
  scoring.py       batch scoring (probability, risk, drivers) for CSVs and the API
  ranking.py       rank new transactions with models trained on your own history
  pilot.py         pilot report on your own labelled history
  pilot_html.py    the report as a shareable page with a chart
  api.py           REST API (/api/score, /api/rank, /api/chat, /api/models, /api/health)
app.py             web app: chat, CSV scoring, API (Gradio mounted on FastAPI)
examples/cudaq_fraud_qnn.py   single-file pure CUDA-Q + PyTorch version
examples/federated-banks/     two banks train one model with NVIDIA FLARE
examples/cuml_baseline.py     scikit-learn baselines on the GPU with cuML
examples/assistant-ui-mascot/ React chat on assistant-ui with the animated mascot
examples/private-pilot/       the scoring server on a private Tailscale network (Docker Compose)
Dockerfile         scoring server image (ghcr.io/eren1907sngr-blip/quantumwallop)
scripts/deploy_space.py   deploy the app to a Hugging Face Space
notebooks/
  colab_quickstart.ipynb
tests/             smoke tests (quantum layer, training, app, scoring, API); no network needed
```

## Pure CUDA-Q example

[`examples/cudaq_fraud_qnn.py`](examples/cudaq_fraud_qnn.py) is a single-file version of the model in plain CUDA-Q +
PyTorch (no PennyLane, no downloads), with batched parameter-shift gradients through `cudaq.observe`. See
[`examples/README.md`](examples/README.md).

## Federated training (two banks, NVIDIA FLARE)

[`examples/federated-banks`](examples/federated-banks) trains one model across two simulated banks with NVIDIA FLARE;
only model weights leave a bank. On real Bitcoin data the small bank usually gained from it and the large bank did not;
gradient boosting stayed well ahead of both. Numbers and limits are in the example's README.

## React chat with the mascot

[`examples/assistant-ui-mascot`](examples/assistant-ui-mascot) is a chat built on
[assistant-ui](https://github.com/assistant-ui/assistant-ui). The mascot scans while the model works, raises an alarm
on high risk and celebrates on low risk. It runs from its folder; the app's own
[Mascot page](https://app.quantumwallop.atmaca.company/#mascot) introduces the character.

The mascot also lives on a phone: open https://app.quantumwallop.atmaca.company/pet/ and add it to the Home Screen. It gets its
own icon, opens full screen and works offline. It walks around, yawns and falls
asleep (at night, when left alone or with the Sleep button) and wants photons. From 09:00 to 22:00 it
wears a suit, at night teddy-bear pajamas, and both change with the season. The page is
[`assets/mascot-pet`](assets/mascot-pet); `python scripts/build_pet_assets.py` redraws its sprites and icons.

## Classical baselines

`python -m src.baselines` trains logistic regression, a tiny MLP and XGBoost on exactly the same splits and
writes `outputs/baselines.json`. Quantum results in this repo are always reported next to these numbers.
[`examples/cuml_baseline.py`](examples/cuml_baseline.py) runs scikit-learn baselines on an NVIDIA GPU through cuML.

## Metrics

Fraud is heavily imbalanced, so accuracy is meaningless. We report **ROC-AUC** and **PR-AUC**
(average precision); PR-AUC is the more honest number for rare-event detection.

## Cite and support

If QuantumWallop helps your work, a ⭐ on GitHub helps others find it. To cite it, use the
**Cite this repository** button on GitHub (from [`CITATION.cff`](CITATION.cff)) or:

```bibtex
@software{senegor_quantumwallop_2026,
  author = {Senegör, Eren},
  title  = {QuantumWallop: hybrid quantum-classical neural networks for fraud detection},
  year   = {2026},
  url    = {https://github.com/eren1907sngr-blip/QuantumWallop}
}
```

Questions, results on your own GPU, or ideas: [open an issue](https://github.com/eren1907sngr-blip/QuantumWallop/issues).

## Disclaimer

This is a **research and educational** project. The quantum circuit runs on a classical simulator and
offers no claimed quantum advantage. It is not a production fraud-detection system, and nothing in this
repository is financial, investment or legal advice. Use at your own risk.

## License

[Atmaca Protected Software License 2.0](LICENSE) (ATMACA-PSL-2.0), since 2 January 2027. In short (the license text is what counts):

- You may read, run and privately modify QuantumWallop for non-commercial personal, educational, evaluation and research use.
- Commercial use, hosting it for others, and republishing it or a modified version need written permission from
  [Atmaca](https://atmaca.company). That includes a company using it in its daily business.

The code is public, but this is not an open-source license. Versions published before that date were released under the
MIT License. Parts made by others keep their own licenses: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
