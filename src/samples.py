"""The results behind "Try it on sample data", trained ahead of time.

The sample never changes, so neither does its result. Training it on the free server took most of a minute and
could run it out of memory, so the results are kept in ``assets/samples/``. Write them again after a change to
the pilot or ranking code::

    python -m src.samples
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .pilot import PilotResult, run_pilot, sample_pilot_frame
from .ranking import Ranking, rank_new

FOLDER = Path(__file__).resolve().parents[1] / "assets" / "samples"
PAST_ROWS = 5000  #: rows of the sample used as history; the rest are the new transactions
NOTE = "This is synthetic sample data, not real transactions; the models were trained on it ahead of time."


def sample_ranking() -> Ranking:
    """The sample's new transactions in review order."""
    about = json.loads((FOLDER / "ranking.json").read_text(encoding="utf-8"))
    return Ranking(pd.read_csv(FOLDER / "ranking.csv"), **about)


def sample_pilot() -> PilotResult:
    """The pilot report on the sample."""
    return PilotResult(**json.loads((FOLDER / "pilot.json").read_text(encoding="utf-8")))


def main() -> None:
    """Train on the sample and store both results."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    frame = sample_pilot_frame(amounts=True)
    ranked = rank_new(frame.iloc[:PAST_ROWS], frame.iloc[PAST_ROWS:].drop(columns="is_fraud"))
    ranked.table.round(4).to_csv(FOLDER / "ranking.csv", index=False)
    about = {"n_history": ranked.n_history, "fraud_history": ranked.fraud_history, "features": ranked.features,
             "notes": [*ranked.notes, NOTE]}
    report = run_pilot(frame)
    report.notes.append(NOTE)
    for name, data in (("ranking", about), ("pilot", asdict(report))):
        (FOLDER / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
