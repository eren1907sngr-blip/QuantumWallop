"""Pilot report: train on a prospect's earlier rows, test on later rows (offline, synthetic data)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.pilot import CURVE_RATES, PilotError, alert_stats, report_markdown, run_pilot, sample_pilot_frame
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
    assert len(r.models) == 3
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
    qnn, boosting, logistic = (m["1%"] for m in r.models.values())
    qnn["caught"], boosting["caught"], logistic["caught"] = 3, 7, 5
    assert "fewer than the best classical model (Gradient boosting: 7)" in headline(r)
    qnn["caught"] = 7
    assert "the same as" in headline(r)
    qnn["caught"] = 8
    assert "more than" in headline(r)
