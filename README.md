# QuantumFraudNet

**Hybrid quantum-classical neural network for financial fraud detection (PyTorch + PennyLane).**

Part of the [Atmaca](https://atmaca.company) brand · Project page: https://quantumfraudnet.atmaca.company

QuantumFraudNet is an open-source research project that pairs a small classical neural network with a
**variational quantum circuit (VQC)** to flag fraudulent credit-card transactions. It is built to run
**100% in the cloud**: datasets stream from OpenML / Hugging Face, training runs on free
Google Colab or GitHub Codespaces CPUs, and trained weights are published to the Hugging Face Hub.
Nothing has to be downloaded or stored on your own computer.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erensezersenegor1907-png/QuantumFraudNet/blob/main/notebooks/colab_quickstart.ipynb)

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
export HF_REPO_ID=your-user/QuantumFraudNet
python -m src.push_to_hub
```

## Data

By default the [OpenML `creditcard` dataset](https://www.openml.org/d/1597) (284,807 European card
transactions, ~0.17% fraud, PCA-anonymised features `V1..V28` plus `Time`, `Amount`) is fetched with
`sklearn.datasets.fetch_openml`. A stratified subsample (`max_samples`, default 20,000) keeps quantum
simulation fast. Use `--source hf --hf_dataset <id> --label_column <col>` for a Hugging Face dataset, or
`--source synthetic` for an offline imbalanced stand-in.

## Configuration

All defaults live in [`config.yaml`](config.yaml):

| Key | Default | Meaning |
|---|---|---|
| `n_qubits` | 4 | qubits = PCA components = encoder width |
| `n_layers` | 2 | variational layers |
| `entangler` | `strong` | `strong` (StronglyEntanglingLayers) or `basic` (BasicEntanglerLayers) |
| `reduction` | `pca` | `pca`, or `none` to let the encoder learn the bottleneck |
| `epochs`, `batch_size`, `lr` | 5, 128, 0.01 | Adam training |

## Project layout

```
src/
  config.py        config.yaml + CLI overrides
  data.py          cloud loading, stratified split, scaling, PCA
  model.py         HybridQNN (encoder → VQC → head)
  train.py         training loop, ROC-AUC / PR-AUC, checkpoints
  push_to_hub.py   uploads weights, config and model card to Hugging Face
notebooks/
  colab_quickstart.ipynb
tests/
  test_forward.py  forward/backward smoke test through the quantum layer
```

## Metrics

Fraud is heavily imbalanced, so accuracy is meaningless. We report **ROC-AUC** and **PR-AUC**
(average precision); PR-AUC is the more honest number for rare-event detection.

## Disclaimer

This is a **research and educational** project. The quantum circuit runs on a classical simulator and
offers no claimed quantum advantage. It is not a production fraud-detection system, and nothing in this
repository is financial, investment or legal advice. Use at your own risk.

## License

[MIT](LICENSE)
