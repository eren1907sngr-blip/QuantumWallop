"""One bank in the federated job: train on its own rows, send back weights only (NVFLARE Client API)."""

from __future__ import annotations

import argparse
import json

import nvflare.client as flare
import torch
from nvflare.app_common.abstract.fl_model import MetaKey

from src.federated import FederatedQNN, Trainer, load_banks, validation_pr_auc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", required=True, help="JSON file written by job.py")
    with open(parser.parse_args().settings, encoding="utf-8") as f:
        settings = json.load(f)

    flare.init()
    # Simulation only: both banks are cut from one public dataset. A real bank loads its own table here.
    site = int(flare.get_site_name().rsplit("-", 1)[1]) - 1
    bank = load_banks(settings["data"], settings["small_bank_share"], settings["train"]["seed"])[site]

    torch.manual_seed(settings["train"]["seed"] + site)
    model = FederatedQNN(**settings["model"])
    trainer = Trainer(model, [bank], settings["train"])

    while flare.is_running():
        received = flare.receive()
        model.load_state_dict(received.params)
        metrics = {"val_pr_auc": validation_pr_auc(model, bank)}  # the shared model, before local training
        if flare.is_evaluate():
            flare.send(flare.FLModel(metrics=metrics))
            continue
        steps = trainer.train_epoch()
        flare.send(flare.FLModel(params={k: v.detach().cpu() for k, v in model.state_dict().items()}, metrics=metrics,
                                 meta={MetaKey.NUM_STEPS_CURRENT_ROUND: steps}))


if __name__ == "__main__":
    main()
