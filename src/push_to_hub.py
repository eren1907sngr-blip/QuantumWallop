"""Upload trained weights, config and an auto-generated model card to Hugging Face Hub.

Requires the ``HF_TOKEN`` and ``HF_REPO_ID`` environment variables (e.g. ``user/QuantumWallop``)::

    export HF_TOKEN=hf_...          # a write token, never commit it
    export HF_REPO_ID=your-user/QuantumWallop
    python -m src.push_to_hub --output_dir outputs
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

GITHUB_URL = "https://github.com/eren1907sngr-blip/QuantumWallop"
HOMEPAGE = "https://quantumwallop.atmaca.company"
LICENSE_FILE = Path(__file__).resolve().parent.parent / "LICENSE"
#: Model card fields for a license Hugging Face does not list.
LICENSE_FIELDS = "license: other\nlicense_name: atmaca-psl-2.0\nlicense_link: LICENSE"


def _source_detail(data_cfg: dict[str, Any]) -> str:
    """Human-readable dataset description for the model card."""
    source = data_cfg.get("source")
    if source == "openml":
        return f" (OpenML id {data_cfg.get('openml_id', '-')})"
    if source == "elliptic":
        return " (Elliptic Bitcoin transaction dataset; 1 = illicit, 0 = licit, unlabelled rows dropped)"
    if source == "hf":
        return f" (Hugging Face dataset `{data_cfg.get('hf_dataset', '-')}`)"
    return ""


def _split_detail(data_cfg: dict[str, Any]) -> str:
    """Describe how the train/val/test split was made."""
    if data_cfg.get("split") == "temporal":
        return (f"temporal split (test = time steps >= {data_cfg.get('temporal_cutoff', '-')}, "
                "train/val = earlier steps)")
    return "stratified train/val/test split"


def _fmt(v: Any) -> str:
    return f"{v:.4f}" if isinstance(v, float) else str(v)


NO_BASELINES_ROW = "| (run `python -m src.baselines` to add classical baselines) | - | - |\n"


def _baseline_rows(baselines: dict[str, dict[str, float]] | None) -> str:
    """Extra table rows for classical baselines trained on the same split (empty if none)."""
    if not baselines:
        return ""
    rows = [f"| {name} (classical) | {_fmt(m.get('roc_auc', '-'))} | {_fmt(m.get('pr_auc', '-'))} |"
            for name, m in baselines.items()]
    return "\n".join(rows) + "\n"


def _alert_rate_section(test: dict[str, Any], baselines: dict[str, Any] | None) -> str:
    """Table: share of fraud caught when reviewing the riskiest X% of transactions."""
    qnn = test.get("fraud_caught_at_alert_rate")
    if not isinstance(qnn, dict) or not qnn:
        return ""
    rates = list(qnn)
    rows = ["| HybridQNN (quantum) | " + " | ".join(_fmt(qnn[r]) for r in rates) + " |"]
    for name, res in (baselines or {}).items():
        caught = res.get("fraud_caught_at_alert_rate") if isinstance(res, dict) else None
        if isinstance(caught, dict):
            rows.append(f"| {name} (classical) | " + " | ".join(_fmt(caught.get(r, "-")) for r in rates) + " |")
    header = "| Model | " + " | ".join(f"Top {r}" for r in rates) + " |"
    return ("\nShare of all test-set fraud caught when a team reviews only the riskiest X% of transactions:\n\n"
            + header + "\n|---|" + "---|" * len(rates) + "\n" + "\n".join(rows) + "\n")


def _risk_level_section(metrics: dict[str, Any]) -> str:
    """Where the app's risk levels start, and how they hold on the test split (empty for older runs)."""
    levels = metrics.get("risk_levels")
    if not levels:
        return ""
    rows = [f"| {name} | {v['cutoff']:.4f} | {v['test_share']:.1%} | {v['test_fraud_caught']:.1%} |"
            for name, v in levels.items()]
    return ("\nRisk levels start at scores measured on the validation split:\n\n"
            "| Risk level | From score | Test transactions at or above | Test fraud at or above |\n|---|---|---|---|\n"
            + "\n".join(rows) + "\n")


def render_model_card(repo_id: str, config: dict[str, Any], metrics: dict[str, Any],
                      baselines: dict[str, dict[str, float]] | None = None) -> str:
    """Build the Hugging Face model card (README.md) from training outputs."""
    test = metrics.get("test", {})
    baseline_rows = _baseline_rows(baselines) or NO_BASELINES_ROW
    data_cfg = metrics.get("config", {}).get("data", {})
    return f"""---
{LICENSE_FIELDS}
library_name: pytorch
tags:
  - quantum-machine-learning
  - pennylane
  - hybrid-quantum-classical
  - fraud-detection
  - tabular-classification
metrics:
  - roc_auc
  - average_precision
---

<img src="https://raw.githubusercontent.com/eren1907sngr-blip/QuantumWallop/main/assets/logo.png" width="120" alt="QuantumWallop logo">

# QuantumWallop

Hybrid quantum-classical neural network for binary financial fraud / anomaly detection,
built with PyTorch and PennyLane (`default.qubit` simulator).

- Code: {GITHUB_URL}
- Project page: {HOMEPAGE}

## Architecture

```
x ({config['in_features']} features) -> Linear -> tanh * pi/2 -> AngleEmbedding({config['n_qubits']} qubits)
  -> {'StronglyEntanglingLayers' if config['entangler'] == 'strong' else 'BasicEntanglerLayers'} x {config['n_layers']} -> <Z_i> -> Linear -> logit
```

## Training data

Source: `{data_cfg.get('source', 'unknown')}`{_source_detail(data_cfg)},
stratified subsample of up to {data_cfg.get('max_samples', '-')} rows, {_split_detail(data_cfg)},
standard scaling, reduction: `{data_cfg.get('reduction', '-')}`. Class imbalance handled with
`pos_weight={_fmt(metrics.get('pos_weight', '-'))}` in `BCEWithLogitsLoss`.

## Results (held-out test split)

| Metric | Value |
|---|---|
| ROC-AUC | {_fmt(test.get('roc_auc', '-'))} |
| PR-AUC (average precision) | {_fmt(test.get('pr_auc', '-'))} |
| Loss | {_fmt(test.get('loss', '-'))} |
| Best epoch | {metrics.get('best_epoch', '-')} |

Classical models trained on exactly the same split, for an honest comparison:

| Model | Test ROC-AUC | Test PR-AUC |
|---|---|---|
| HybridQNN (quantum) | {_fmt(test.get('roc_auc', '-'))} | {_fmt(test.get('pr_auc', '-'))} |
{baseline_rows}
{_alert_rate_section(test, baselines)}{_risk_level_section(metrics)}
## Usage

```python
import torch
from src.model import HybridQNN, ModelConfig
from huggingface_hub import hf_hub_download

ckpt = torch.load(hf_hub_download("{repo_id}", "model.pt"), weights_only=True)
model = HybridQNN(ModelConfig(**ckpt["config"]))
model.load_state_dict(ckpt["state_dict"])
# Apply ckpt["preprocessing"] (scaler mean/scale, then PCA) to raw features before inference.
```

## License

Atmaca Protected Software License 2.0 (ATMACA-PSL-2.0, see `LICENSE`): free for non-commercial personal, educational, evaluation and
research use. Commercial use needs written permission from [Atmaca](https://atmaca.company).

## Disclaimer

Research and educational use only. This model is a simulated quantum ML experiment, not a
production fraud system, and nothing here is financial advice.
"""


def push(output_dir: Path, repo_id: str, token: str, private: bool = False) -> str:
    """Create the Hub repo if needed and upload weights, config, metrics and card."""
    ckpt, cfg_path, met_path = (output_dir / n for n in ("model.pt", "config.json", "metrics.json"))
    for p in (ckpt, cfg_path, met_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found; run `python -m src.train` first")
    config = json.loads(cfg_path.read_text())
    metrics = json.loads(met_path.read_text())
    base_path = output_dir / "baselines.json"
    baselines = json.loads(base_path.read_text()) if base_path.exists() else None
    (output_dir / "README.md").write_text(render_model_card(repo_id, config, metrics, baselines))

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(repo_id=repo_id, folder_path=str(output_dir),
                      allow_patterns=["model.pt", "config.json", "metrics.json", "baselines.json", "README.md"],
                      commit_message="Upload QuantumWallop weights and model card")
    api.upload_file(repo_id=repo_id, path_or_fileobj=str(LICENSE_FILE), path_in_repo="LICENSE",
                    commit_message="Add the license")
    return f"https://huggingface.co/{repo_id}"


def relicense_card(card: str) -> str:
    """Return a published model card with the current license in its header and a license section; the rest stays."""
    head, body = re.fullmatch(r"---\n(.*?\n)---\n(.*)", card, flags=re.S).groups()
    fields = [line for line in head.splitlines() if not re.match(r"license(_name|_link)?:", line)]
    fresh = render_model_card("", {"in_features": 0, "n_qubits": 0, "n_layers": 0, "entangler": "strong"}, {})
    section = re.search(r"## License\n.*?(?=## Disclaimer)", fresh, flags=re.S).group()
    body = re.sub(r"## License\n.*?(?=## |\Z)", "", body, flags=re.S)
    before, found, after = body.partition("## Disclaimer")
    body = before + section + found + after if found else f"{body.rstrip()}\n\n{section.rstrip()}\n"
    return "---\n" + "\n".join([LICENSE_FIELDS, *fields]) + "\n---\n" + body


def update_license(repo_id: str, token: str) -> str:
    """Put the current license on an already published model without touching its weights or results."""
    card = Path(hf_hub_download(repo_id, "README.md", token=token)).read_text(encoding="utf-8")
    api = HfApi(token=token)
    for path, content in (("LICENSE", LICENSE_FILE.read_bytes()), ("README.md", relicense_card(card).encode())):
        api.upload_file(repo_id=repo_id, path_or_fileobj=content, path_in_repo=path,
                        commit_message="Use the Atmaca Protected Software License 2.0 (ATMACA-PSL-2.0)")
    return f"https://huggingface.co/{repo_id}"


def add_risk_levels(output_dir: Path) -> dict[str, Any]:
    """Measure the risk levels of an already trained model in ``output_dir``; its weights stay as they are."""
    import torch

    from .data import load_data
    from .model import HybridQNN, ModelConfig
    from .train import measure_risk_levels

    ckpt = torch.load(output_dir / "model.pt", weights_only=True)
    metrics = json.loads((output_dir / "metrics.json").read_text())
    cfg = metrics["config"]
    data = load_data(cfg["data"], n_qubits=int(cfg["model"]["n_qubits"]), seed=int(cfg["train"]["seed"]))
    mean = torch.tensor(data.scaler.mean_, dtype=torch.float32)
    if not torch.allclose(mean, ckpt["preprocessing"]["scaler_mean"], rtol=1e-3, atol=1e-3):
        raise ValueError("the data split differs from the one this model was trained on")
    model = HybridQNN(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    ckpt["risk_levels"], metrics["risk_levels"] = measure_risk_levels(model, data)
    ckpt["metrics"] = {**ckpt["metrics"], "risk_levels": metrics["risk_levels"]}
    torch.save(ckpt, output_dir / "model.pt")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics["risk_levels"]


def update_risk_levels(repo_id: str, token: str, output_dir: Path) -> str:
    """Add measured risk levels to an already published model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    published = HfApi(token=token).list_repo_files(repo_id)
    for name in ("model.pt", "config.json", "metrics.json", "baselines.json"):
        if name in published:
            hf_hub_download(repo_id, name, token=token, local_dir=output_dir)
    print("risk levels:", json.dumps(add_risk_levels(output_dir)))
    return push(output_dir, repo_id, token)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Push QuantumWallop to Hugging Face Hub")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--license_only", action="store_true",
                        help="only put the current license on the published model")
    parser.add_argument("--risk_levels_only", action="store_true",
                        help="only measure the risk levels of the published model and add them")
    args = parser.parse_args(argv)
    token, repo_id = os.environ.get("HF_TOKEN"), os.environ.get("HF_REPO_ID")
    if not token or not repo_id:
        raise SystemExit("Set HF_TOKEN and HF_REPO_ID environment variables first.")
    if args.license_only:
        print("License updated:", update_license(repo_id, token))
        return
    if args.risk_levels_only:
        print("Risk levels added:", update_risk_levels(repo_id, token, Path(args.output_dir)))
        return
    print("Uploaded:", push(Path(args.output_dir), repo_id, token, args.private))


if __name__ == "__main__":
    main()
