"""Text columns of an export: which are used, and how they become numbers (offline)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.pilot import PilotError, report_markdown, run_pilot
from src.pilot_html import report_html
from src.ranking import rank_new
from src.text_columns import TextEncoder


@pytest.fixture(scope="module")
def export() -> pd.DataFrame:
    """Fraud happens mostly in transfers; the country is noise; names never repeat."""
    rng = np.random.default_rng(0)
    n = 3000
    kind = rng.choice(["transfer", "payment", "cash in", "debit"], n, p=[0.1, 0.5, 0.2, 0.2])
    return pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=n, freq="h").astype(str),
        "amount": rng.lognormal(3, 1, n).round(2),
        "type": kind,
        "country": rng.choice(["US", "CA", "GB"], n),
        "customer": [f"name {i}" for i in range(n)],
        "is_fraud": (rng.random(n) < np.where(kind == "transfer", 0.4, 0.005)).astype(int),
    })


def test_picks_only_columns_linked_to_fraud(export: pd.DataFrame) -> None:
    enc = TextEncoder()
    X = enc.fit_transform(export[["type", "country", "customer"]], export["is_fraud"].to_numpy())
    assert enc.columns == ["type"] and X.shape == (len(export), 1) and not enc.notes()
    other = pd.DataFrame({"type": [" TRANSFER ", "payment", "never seen", None]})
    transfer, payment, unseen, blank = enc.transform(other)[:, 0]
    assert payment < unseen < transfer and blank == unseen


def test_training_rows_do_not_see_their_own_label() -> None:
    y = np.zeros(400, dtype=int)
    y[::8] = 1
    groups = pd.Series(np.where(y == 1, "a", "b"))
    groups[8:16] = "rare"  # holds exactly one fraud case, row 8
    X = TextEncoder().fit_transform(pd.DataFrame({"g": groups}), y)
    rare_fraud, rare_normal = X[8, 0], X[9:16, 0]
    assert rare_fraud <= rare_normal.max()  # its own fraud label must not raise its value


def test_warns_about_columns_filled_in_after_the_fraud(export: pd.DataFrame) -> None:
    df = export.assign(status=np.where(export["is_fraud"] == 1, "Reversed", "ok"))
    enc = TextEncoder()
    enc.fit_transform(df[["status"]], df["is_fraud"].to_numpy())
    assert enc.suspects == [("status", "reversed")] and "remove the column" in enc.notes()[0]


#: Added when the time column holds clock times.
HOURS = ("time of day (sine)", "time of day (cosine)")


def test_pilot_uses_text_and_reports_the_rest(export: pd.DataFrame) -> None:
    r = run_pilot(export, epochs=1, ensemble=1)
    assert r.features == ["amount", *HOURS, "type"] and r.dropped_columns == ["country", "customer"]
    without = run_pilot(export.drop(columns="type"), epochs=1, ensemble=1)
    name = "Gradient boosting (classical)"
    assert r.models[name]["5%"]["caught"] > without.models[name]["5%"]["caught"]
    assert "Columns not used" in report_markdown(r) and "country, customer" in report_html(r)
    assert run_pilot(export.drop(columns="amount"), epochs=1, ensemble=1).features == [*HOURS, "type"]  # text alone is enough
    with pytest.raises(PilotError, match="No usable columns"):
        run_pilot(export[["date", "customer", "is_fraud"]])


def test_ranking_uses_text(export: pd.DataFrame) -> None:
    new = export.iloc[2500:].drop(columns="is_fraud").rename(columns={"type": "Type "})
    r = rank_new(export.iloc[:2500], new, epochs=1, ensemble=1)
    assert r.features == ["amount", "type", *HOURS]
    assert (r.table["Type "].head(25) == "transfer").mean() > 0.9
    no_type = rank_new(export.iloc[:2500], new.drop(columns="Type "), epochs=1, ensemble=1)
    assert no_type.features == ["amount", *HOURS]  # the new file lacks it, so it isn't learned from either
