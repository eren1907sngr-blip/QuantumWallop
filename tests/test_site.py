"""The website's opening picture must match what the page says about it."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import numpy as np
import torch

from src.model import build_qlayer

SITE = Path(__file__).resolve().parents[1] / "site"


def test_ranks_match_the_page() -> None:
    """Every list is a full ranking, and the quantum one starts with 140 illicit transactions."""
    data = json.loads((SITE / "assets" / "ranks.js").read_text().split("window.RANKS = ")[1].rstrip(";\n"))
    bad = np.unpackbits(np.frombuffer(base64.b64decode(data["bits"]), np.uint8))[: data["n"]]
    assert (data["n"], data["illicit"], int(bad.sum())) == (13_969, 879, 879)
    for model in ("quantum", "boosting", "logistic"):
        order = np.frombuffer(base64.b64decode(data[model]), "<u2")
        assert np.array_equal(np.sort(order), np.arange(data["n"]))
        if model == "quantum":
            assert bad[order[:140]].sum() == 140


def test_card_bars_match_the_saved_results() -> None:
    """The bars in the page are the saved results at the riskiest 1%, in the order the page's script gives them."""
    data = json.loads((SITE / "assets" / "cards.js").read_text().split("window.CARDS = ")[1].rstrip(";\n"))
    page = (SITE / "index.html").read_text()
    bars = re.findall(r'data-model="(\w+)">.*?--n:(\d+)"></i><b>(\d+)</b>', page)
    reviewed = int(re.search(r'id="cardCount"[^>]*value="(\d+)"', page)[1])
    assert reviewed == round(data["n"] / 100) and {m for m, *_ in bars} == set(data["places"])
    for model, width, number in bars:
        assert int(width) == int(number) == sum(p <= reviewed for p in data["places"][model]), model
    assert [int(b[2]) for b in bars] == sorted((int(b[2]) for b in bars), reverse=True)


def test_local_links_exist() -> None:
    """Every file and every section the page links to is there."""
    page = (SITE / "index.html").read_text()
    for ref in re.findall(r'(?:href|src)="([^":]+)"', page):
        assert f'id="{ref[1:]}"' in page if ref.startswith("#") else (SITE / ref).exists(), ref


def test_circuit_matches_the_model() -> None:
    """The exported weights and angles give the scores the page shows, in PennyLane's own circuit."""
    data = json.loads((SITE / "assets" / "circuit.js").read_text().split("window.CIRCUIT = ")[1].rstrip(";\n"))
    layer = build_qlayer(4, 2, reupload=True)
    with torch.no_grad():
        layer.weights.copy_(torch.tensor(data["weights"]))
        for example in data["examples"].values():
            z = layer(torch.tensor([example["angles"]], dtype=torch.float32)).double().numpy().ravel()
            score = 1 / (1 + np.exp(-(z @ np.array(data["head"]) + data["bias"])))
            assert abs(score - example["score"]) < 1e-3
