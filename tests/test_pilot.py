"""Pilot report: train on a prospect's earlier rows, test on later rows (offline, synthetic data)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.pilot import (
    CURVE_RATES,
    PilotError,
    alert_stats,
    combine_scores,
    combined_sentence,
    report_markdown,
    run_pilot,
    sample_pilot_frame,
    value_caught,
)
from src.pilot_html import headline, report_html


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return sample_pilot_frame(n_rows=2500)


def test_alert_stats_counts_top_share() -> None:
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    st = alert_stats(y, s, 0.2)  # top 2 rows
    assert st == {"alerts": 2, "caught": 1, "recall": 0.5, "precision": 0.5}


def test_run_pilot_time_split_and_report(sample: pd.DataFrame) -> None:
    r = run_pilot(sample, epochs=1, ensemble=2)
    assert "timestamp" in r.split
    assert r.n_train + r.n_test == len(sample)
    assert "transaction_id" in r.dropped_columns and "is_fraud" not in r.features
    assert len(r.models) == 5
    for m in r.models.values():
        assert 0.0 <= m["pr_auc"] <= 1.0
        assert m["1%"]["alerts"] == round(0.01 * r.n_test)
    md = report_markdown(r)
    assert "riskiest 1%" in md and "not financial advice" in md


def test_run_pilot_random_split_and_text_labels(sample: pd.DataFrame) -> None:
    df = sample.drop(columns=["timestamp"]).rename(columns={"is_fraud": "Outcome"})
    df["Outcome"] = np.where(df["Outcome"] == 1, "fraud", "legit")
    r = run_pilot(df, label_column="outcome", epochs=1, ensemble=1)
    assert r.split.startswith("random")


def test_pilot_errors_are_explained(sample: pd.DataFrame) -> None:
    with pytest.raises(PilotError, match="label"):
        run_pilot(sample.drop(columns=["is_fraud"]))
    with pytest.raises(PilotError, match="not found"):
        run_pilot(sample, label_column="nope")
    few = sample.copy()
    few["is_fraud"] = 0
    few.loc[:3, "is_fraud"] = 1
    with pytest.raises(PilotError, match="fraud cases"):
        run_pilot(few)
    bad = sample.copy()
    bad["is_fraud"] = bad["is_fraud"] * 2
    with pytest.raises(PilotError, match="0/1"):
        run_pilot(bad)


def test_messy_uploads_are_cleaned(sample: pd.DataFrame) -> None:
    df = sample.copy()
    df.insert(0, "Unnamed: 0", range(len(df)))            # exported index: must not be a feature
    df["feature_0"] = df["feature_0"].map(lambda v: f"${v:,.2f}")  # numbers stored as text
    df.loc[3, "feature_0"] = "n/a"
    df["feature_1"] = df["feature_1"].where(df.index % 9 != 0, np.inf)
    df["huge"] = np.where(df.index % 2, 1e300, -1e300)
    df["is_fraud"] = df["is_fraud"].astype(object)
    df.loc[7, "is_fraud"] = None                          # unlabelled row is skipped
    df = df.rename(columns={"is_fraud": " IS_FRAUD "})
    r = run_pilot(df, epochs=1, ensemble=1)
    assert "Unnamed: 0" in r.dropped_columns and "transaction_id" in r.dropped_columns
    assert "feature_0" in r.features and "huge" in r.features
    assert any("no label" in n for n in r.notes)


def test_bad_auto_time_column_falls_back_to_random(sample: pd.DataFrame) -> None:
    df = sample.copy()
    df["timestamp"] = "unknown"
    r = run_pilot(df, epochs=1, ensemble=1)
    assert r.split.startswith("random") and any("isn't a date" in n for n in r.notes)
    with pytest.raises(PilotError, match="neither numeric nor a date"):
        run_pilot(df, time_column="timestamp", epochs=1, ensemble=1)


def test_html_report_has_chart_and_escapes_column_names(sample: pd.DataFrame) -> None:
    df = sample.rename(columns={"transaction_id": "<script>alert(1)</script>"})
    r = run_pilot(df, epochs=1, ensemble=1)
    assert set(r.curves) == set(r.models)
    for name, curve in r.curves.items():
        assert len(curve) == len(CURVE_RATES) and curve == sorted(curve)  # reviewing more never catches less
        assert curve[CURVE_RATES.index(0.01)] == r.models[name]["1%"]["recall"]
    page = report_html(r)
    assert "<svg" in page and "not financial advice" in page
    assert "<script" not in page and "&lt;script&gt;" in page


def test_headline_says_when_a_classical_model_wins(sample: pd.DataFrame) -> None:
    r = run_pilot(sample, epochs=1, ensemble=1)
    qnn, boosting, forest, logistic, combined = (m["1%"] for m in r.models.values())
    combined["caught"] = 99  # part quantum, so never "the best classical model"
    qnn["caught"], boosting["caught"], forest["caught"], logistic["caught"] = 3, 7, 6, 5
    assert "fewer than the best classical model (Gradient boosting: 7)" in headline(r)
    qnn["caught"] = 7
    assert "the same as" in headline(r)
    qnn["caught"] = 8
    assert "more than" in headline(r)


def test_combined_list_keeps_what_either_model_is_sure_about(sample: pd.DataFrame) -> None:
    a, b = np.array([0.9, 0.2, 0.3, 0.8, 0.1]), np.array([0.2, 0.9, 0.3, 0.1, 0.8])
    assert set(np.argsort(-combine_scores(a, b))[:2]) == {0, 1}  # top of one list beats third in both
    assert np.array_equal(combine_scores(a, b), combine_scores(a * 100, b))  # only the order counts
    r = run_pilot(sample, epochs=1, ensemble=1)
    assert combined_sentence(r) in report_markdown(r) and combined_sentence(r) in report_html(r)


def test_value_caught_adds_only_fraud_in_the_top_rows() -> None:
    y, amounts = np.array([1, 0, 1, 0]), np.array([100.0, 999.0, 50.0, 5.0])
    assert value_caught(y, np.array([0.9, 0.8, 0.1, 0.0]), amounts, 0.5) == 100.0


def test_report_shows_money_only_when_amounts_exist(sample: pd.DataFrame) -> None:
    plain = run_pilot(sample, epochs=1, ensemble=1)
    assert plain.fraud_value == 0 and "Fraud amount" not in report_html(plain)
    df = sample.copy()
    df["Amt"] = [f"${v:,.2f}" for v in np.linspace(-50, 5000, len(df))]  # text amounts, with refunds
    r = run_pilot(df, epochs=1, ensemble=1)
    test = df.sort_values("timestamp").iloc[r.n_train:]
    expected = pd.to_numeric(test["Amt"].str.replace(r"[$,]", "", regex=True)).clip(0)[test["is_fraud"] == 1].sum()
    assert r.amount_column == "Amt" and r.fraud_value == pytest.approx(expected)
    assert all(0 <= m["1%"]["value"] <= m["5%"]["value"] <= r.fraud_value for m in r.models.values())
    assert "Fraud amount" in report_html(r) and "in known fraud" in report_markdown(r)
    with pytest.raises(PilotError, match="not numeric"):
        run_pilot(df, amount_column="transaction_id", epochs=1, ensemble=1)


def test_adam_matches_torch() -> None:
    from src.adam import Adam

    X, target = torch.randn(64, 5, generator=torch.Generator().manual_seed(1)), torch.ones(64, 1)
    weights = []
    for optimizer in (Adam, torch.optim.Adam):
        torch.manual_seed(0)
        layer = torch.nn.Linear(5, 1)
        opt = optimizer(layer.parameters(), lr=0.05)
        for _ in range(40):
            opt.zero_grad()
            torch.nn.functional.mse_loss(torch.tanh(layer(X)), target).backward()
            opt.step()
        weights.append(torch.cat([p.detach().ravel() for p in layer.parameters()]))
    assert torch.allclose(weights[0], weights[1], atol=1e-6)


def test_training_leaves_pytorchs_compiler_unloaded() -> None:
    """It costs about 75 MB, which the 512 MB demo server does not have."""
    import subprocess
    import sys

    code = ("import sys; from src.pilot import run_pilot, sample_pilot_frame; "
            "run_pilot(sample_pilot_frame(1500), epochs=1, ensemble=1); "
            "sys.exit('torch._dynamo' in sys.modules or 'sympy' in sys.modules)")
    assert subprocess.run([sys.executable, "-c", code], check=False, timeout=120).returncode == 0


def test_training_slot_waits_and_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    from src import ranking

    said: list[str] = []
    monkeypatch.setattr(ranking, "MAX_WAIT", 1.5)
    with (ranking.training_slot(), pytest.raises(PilotError, match="other visitors"),
          ranking.training_slot(lambda _, text: said.append(text))):
        pass
    assert said and "Waiting" in said[0]
    with ranking.training_slot():  # free again
        pass


def test_stored_samples_match_the_code() -> None:
    """The sample buttons show stored results; ``python -m src.samples`` writes them again."""
    from src.samples import sample_pilot, sample_ranking

    frame = sample_pilot_frame(amounts=True)
    ranked, report = sample_ranking(), sample_pilot()
    assert sorted(ranked.table["transaction_id"]) == sorted(frame["transaction_id"][5000:])
    assert list(ranked.table["review_rank"]) == list(range(1, 1001))
    assert report.n_rows == len(frame) and "QuantumWallop QNN" in report_html(report)
    for notes in (ranked.notes, report.notes):
        assert "synthetic" in " ".join(notes) and "ahead of time" in " ".join(notes)
