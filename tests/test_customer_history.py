"""Customer-history signals: past-only, no identity as a number, and a clear gain when fraud is out of pattern."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.customer_history import CustomerColumns, history_features, hour_features
from src.pilot import BOOSTING_NAME, prepare_split, run_pilot
from src.ranking import rank_new


@pytest.fixture(scope="module")
def payments() -> pd.DataFrame:
    """60 customers with their own usual amount; a fraud is far above it but normal for other customers."""
    rng = np.random.default_rng(0)
    n = 6000
    who = rng.integers(0, 60, n)
    usual = np.exp(rng.uniform(1, 6, 60))
    fraud = (rng.random(n) < 0.03).astype(int)
    return pd.DataFrame({
        "time": pd.date_range("2026-01-01", periods=n, freq="13min").astype(str),
        "card_number": 4000_0000_0000 + who * 977,
        "city": [f"town {w}" for w in who], "latitude": 30 + who * 0.17,
        "amount": (usual[who] * np.exp(rng.normal(0, 0.2, n)) * np.where(fraud, 8, 1)).round(2),
        "account_balance": rng.lognormal(6, 1, n).round(2), "is_fraud": fraud})


def test_finds_customers_and_what_only_identifies_them(payments: pd.DataFrame) -> None:
    c = CustomerColumns(payments.drop(columns=["time", "amount", "is_fraud"]))
    assert c.payer == "card_number" and c.groups == ["card_number"]
    assert c.identifying == ["city", "latitude"]
    d = pd.DataFrame({"cc_num": np.arange(100) % 25, "merchantId": np.arange(100) % 30, "account_age": np.arange(100) % 40})
    assert CustomerColumns(d).names == ["cc_num", "merchantId"]


def test_signals_use_only_earlier_rows() -> None:
    groups = pd.DataFrame({"card": ["a", "b", "a", "a", None, None]})
    time, amount = np.array([30.0, 0, 10, 20, 5, 6]), np.array([100.0, 7, 10, 10, 9, 9])
    f = history_features(groups, time, amount)
    assert np.allclose(np.expm1(f["card: earlier payments"]), [2, 0, 0, 1, 0, 0])  # blanks have no history
    assert np.isclose(f["card: amount against usual"][0], np.log(101 / 11))
    assert np.allclose(f["card: amount against highest"][[1, 2, 3]], 0)
    changed = history_features(groups, time, np.where(time == 30, 1e6, amount))  # the latest row changes ...
    pd.testing.assert_frame_equal(changed.drop(index=0), f.drop(index=0))  # ... and no earlier one does
    assert hour_features(pd.Series(["2026-01-01", "2026-01-02"])).empty  # days only: no time of day


def test_pilot_and_ranking_compare_with_the_customer(payments: pd.DataFrame) -> None:
    s = prepare_split(payments)
    assert not {"card_number", "city", "latitude"} & set(s.features)
    assert "card_number: amount against usual" in s.features and "card_number" not in s.dropped_columns
    r = run_pilot(payments, epochs=1, ensemble=1)
    assert r.models[BOOSTING_NAME]["pr_auc"] > 0.9
    plain = run_pilot(payments.drop(columns=["card_number", "city", "latitude"]), epochs=1, ensemble=1)
    assert plain.models[BOOSTING_NAME]["pr_auc"] < 0.5

    past, new = payments.iloc[:5000], payments.iloc[5000:]
    ranked = rank_new(past, new.drop(columns="is_fraud"), epochs=1, ensemble=1)
    first = new["is_fraud"].to_numpy()[ranked.table.index[:20]]
    assert first.mean() > 0.8 and "card_number: amount against usual" in ranked.features
    without = rank_new(past, new.drop(columns=["is_fraud", "time"]), epochs=1, ensemble=1)
    assert any("Add the time column" in n for n in without.notes)
