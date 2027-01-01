"""Write ``site/assets/cards.js``: the saved results behind the website's card payments chart.

Reads the published leaderboard (or a copy of it) and keeps, for every model, the places of the known
fraud cases among the payments it would review first. No features and no transaction ids::

    python scripts/build_card_data.py [leaderboard.json]

The page loads newer daily results on top of it. Research demo, not financial advice.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.leaderboard import DEFAULT_URL  # noqa: E402


def main(source: str | None = None) -> None:
    """Turn the 1s and 0s of each list into the places of the 1s."""
    text = Path(source).read_text() if source else urllib.request.urlopen(DEFAULT_URL, timeout=30).read()
    board = json.loads(text)
    cards = board["datasets"]["creditcard"]
    out = {"date": board["updated_at"][:10], "n": cards["n_test"], "fraud": cards["fraud_test"],
           "places": {model: [i + 1 for i, hit in enumerate(hits) if hit == "1"]
                      for model, hits in cards["first_hits"].items()}}
    path = ROOT / "site" / "assets" / "cards.js"
    path.write_text("// Written by scripts/build_card_data.py\nwindow.CARDS = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print(out["date"], {m: sum(p <= cards["alerts_1pct"] for p in places) for m, places in out["places"].items()})


if __name__ == "__main__":
    main(*sys.argv[1:2])
