"""Two simulated banks train one fraud model with NVIDIA FLARE, without pooling their rows.

    pip install -r requirements.txt "nvflare[PT]>=2.9"
    python examples/federated-banks/job.py                                       # synthetic, offline
    python examples/federated-banks/job.py --source elliptic --split temporal    # real Bitcoin data

Compares three ways to train, each scored on both banks' own test rows: every bank alone,
federated (this job), and all rows pooled in one place (what privacy rules usually forbid).
A classical model (gradient boosting, each bank alone) is scored next to them for an honest comparison.
Every quantum model sees each of its training rows ``--epochs`` times. Research example, not financial advice.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe.sim_env import SimEnv
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))

from src.config import build_parser, load_config, merge_cli  # noqa: E402
from src.federated import FederatedQNN, Trainer, load_banks, score_on_test  # noqa: E402
from src.metrics import fraud_caught_at_alert_rates  # noqa: E402

BANKS = ("large bank", "small bank")


def train_locally(banks: list, settings: dict) -> FederatedQNN:
    """Plain training in one place, for the 'alone' and 'pooled' comparisons."""
    torch.manual_seed(settings["train"]["seed"])
    model = FederatedQNN(**settings["model"])
    trainer = Trainer(model, banks, settings["train"])
    for _ in range(settings["train"]["epochs"]):
        trainer.train_epoch()
    return model


def boosting_alone(bank, seed: int) -> dict:
    """Test metrics of gradient boosting trained on one bank's rows."""
    model = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed).fit(bank.X_train, bank.y_train)
    probs = model.predict_proba(bank.X_test)[:, 1]
    return {"roc_auc": float(roc_auc_score(bank.y_test, probs)),
            "pr_auc": float(average_precision_score(bank.y_test, probs)),
            "fraud_caught_at_alert_rate": fraud_caught_at_alert_rates(bank.y_test, probs)}


def train_federated(settings: dict, out_dir: Path) -> FederatedQNN:
    """Run the FLARE simulation (one local epoch per round) and load the final shared model."""
    settings_file = out_dir / "settings.json"
    settings_file.write_text(json.dumps(settings, indent=2))
    torch.manual_seed(settings["train"]["seed"])
    initial = FederatedQNN(**settings["model"])
    initial_file = out_dir / "initial_model.pt"
    torch.save(initial.state_dict(), initial_file)  # the same starting weights as the local runs
    recipe = FedAvgRecipe(
        name="quantumwallop-two-banks", min_clients=len(BANKS), num_rounds=settings["train"]["epochs"],
        model={"class_path": "src.federated.FederatedQNN", "args": settings["model"]},
        initial_ckpt=str(initial_file), train_script=str(Path(__file__).with_name("client.py")),
        train_args=f"--settings {settings_file}", key_metric="val_pr_auc",
    )
    run = recipe.execute(SimEnv(num_clients=len(BANKS), workspace_root=str(out_dir / "workspace")))
    saved = sorted(Path(run.get_result()).rglob("FL_global_model.pt"))
    if not saved:
        raise RuntimeError("the federated job finished without a model; see the FLARE log above")
    model = FederatedQNN(**settings["model"])
    model.load_state_dict(torch.load(saved[0], weights_only=True)["model"])
    return model


def main() -> None:
    cfg = load_config()
    parser = build_parser(cfg, __doc__.splitlines()[0])
    parser.add_argument("--small_bank_share", type=float, default=0.2, help="share of all rows held by the small bank")
    args = parser.parse_args()
    cfg = merge_cli(load_config(args.config), args)
    out_dir = Path(cfg["train"]["output_dir"]).resolve() / "federated"
    out_dir.mkdir(parents=True, exist_ok=True)

    banks = load_banks(cfg["data"], args.small_bank_share, cfg["train"]["seed"])
    model_args = {**cfg["model"], "in_features": banks[0].n_features}
    settings = {"data": cfg["data"], "model": model_args, "train": cfg["train"],
                "small_bank_share": args.small_bank_share}
    for name, bank in zip(BANKS, banks, strict=True):
        print(f"{name}: {len(bank.y_train)} training rows, {int(bank.y_train.sum())} of them fraud")

    alone = [train_locally([bank], settings) for bank in banks]
    pooled = train_locally(banks, settings)
    shared = train_federated(settings, out_dir)

    results = {}
    print(f"\n{'':12s}{'':18s}{'PR-AUC':>8s}{'ROC-AUC':>9s}{'fraud caught, top 1%':>22s}")
    for i, name in enumerate(BANKS):
        results[name] = {way: score_on_test(model, banks[i])
                         for way, model in (("alone", alone[i]), ("federated", shared), ("pooled", pooled))}
        results[name]["boosting, alone"] = boosting_alone(banks[i], cfg["train"]["seed"])
        for way, m in results[name].items():
            print(f"{name:12s}{way:18s}{m['pr_auc']:8.3f}{m['roc_auc']:9.3f}"
                  f"{m['fraud_caught_at_alert_rate']['1%']:22.1%}")
    (out_dir / "results.json").write_text(json.dumps({"settings": settings, "results": results}, indent=2))
    print(f"\nwrote {out_dir / 'results.json'}. Research example, not financial advice.")


if __name__ == "__main__":
    main()
