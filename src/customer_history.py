"""What is unusual for this customer? Signals from earlier rows of the same customer, card or merchant.

A single payment often looks normal; fraud shows when it is compared with what the same customer did before.
For every column that names a customer, card, account, device or merchant, each row gets: how many earlier
rows that customer has, the time since the last one and since the fifth last, and how the amount compares
with the customer's usual and highest amount. Only earlier rows are used, so nothing from the future leaks in,
and no labels are used.

Card numbers, zip codes and the like are names, not quantities, so they are not fed to the models as numbers.
Details that only tell customers apart (street, birth date, home coordinates) are left out too: with a few
hundred known cases, models learn by heart who was defrauded once instead of what fraud looks like.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

#: Column names of whoever pays, and of other parties or devices a payment can be grouped by.
PAYER = re.compile(r"(?:^|[_ .-])(?:customers?|clients?|cards?|cc|accounts?|acct|users?|members?|senders?|payers?|"
                   r"cardholders?|orig|name_?orig|iban|pan|uid)(?:$|[_ .-])", re.IGNORECASE)
OTHER = re.compile(r"(?:^|[_ .-])(?:merchants?|sellers?|shops?|stores?|terminals?|devices?|emails?|phones?|ip|"
                   r"receivers?|recipients?|payees?|beneficiary|name_?dest|dest|wallets?|zip|zip_?code|postcode|"
                   r"postal_?code)(?:$|[_ .-])", re.IGNORECASE)
NOT_A_NAME = re.compile(r"(?:^|[_ .-])(?:amount|amt|balance|count|number_of|num_of|age|type|limit|score|rate|country|days|"
                        r"months|total|sum|avg|mean|old|new|present|status|category)(?:$|[_ .-])", re.IGNORECASE)
MAX_GROUPS = 3  #: columns turned into history signals at most
MIN_VALUES = 20  #: fewer different values than this describe a kind of payment, not a customer
COUNT_CAP = 10  #: earlier rows are counted up to here, so the signal does not simply grow with time


def _spaced(name: str) -> str:
    """``customerId`` -> ``customer_Id``, so the patterns see separate words."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", "_", str(name))


def _names_someone(name: str, s: pd.Series, pattern: re.Pattern[str]) -> bool:
    name = _spaced(name)
    if not pattern.search(name) or NOT_A_NAME.search(name):
        return False
    if pd.api.types.is_bool_dtype(s):
        return False
    if pd.api.types.is_numeric_dtype(s):  # 4.5 is a quantity, 4512 may be a card
        v = s.dropna()
        return bool(len(v)) and bool((v % 1 == 0).all()) and v.nunique() >= MIN_VALUES
    return s.nunique() >= MIN_VALUES


class CustomerColumns:
    """Which columns name a customer or another party, and which only tell customers apart."""

    def __init__(self, df: pd.DataFrame) -> None:
        payers = [c for c in df.columns if _names_someone(c, df[c], PAYER)]
        others = [c for c in df.columns if c not in payers and _names_someone(c, df[c], OTHER)]
        self.names = payers + others
        repeats = [c for c in self.names if df[c].nunique() <= len(df) / 2]
        self.payer = next((c for c in payers if c in repeats), None)
        self.identifying = self._identifying(df) if self.payer else []
        self.groups = [c for c in repeats if c not in self.identifying][:MAX_GROUPS]

    def _identifying(self, df: pd.DataFrame) -> list[str]:
        """Columns with one value per customer and (nearly) one customer per value."""
        by = df.groupby(self.payer)
        n = by.ngroups
        return [c for c in df.columns if c != self.payer and n / 2 < df[c].nunique() <= n
                and (by[c].nunique() <= 1).mean() > 0.95]

    def not_numbers(self) -> list[str]:
        """Columns that must not be used as quantities."""
        return [*self.names, *(c for c in self.identifying if c not in self.names)]

    def not_text(self) -> list[str]:
        """Columns whose past fraud rate would only say which customer was hit before."""
        return [*([self.payer] if self.payer else []), *self.identifying]

    def notes(self, compared: bool) -> list[str]:
        """What the reader of a report should know about these columns."""
        out = []
        if compared and self.groups:
            out.append("Each payment was also compared with earlier rows that have the same "
                       f"{' / '.join(self.groups)} (how recent, how many, usual and highest amount).")
        elif self.groups:
            out.append(f"Rows could not be compared over time. With a time column, each payment is also compared with "
                       f"earlier rows that have the same {' / '.join(self.groups)}.")
        if self.identifying:
            shown = ", ".join(self.identifying[:8]) + (" ..." if len(self.identifying) > 8 else "")
            out.append(f"Left out because they only tell customers apart: {shown}.")
        return out


def group_keys(s: pd.Series) -> pd.Series:
    """Values to group by: a number and the same number written as text count as one customer; blanks stay blank."""
    numbers = pd.to_numeric(s, errors="coerce")
    if (numbers.notna() == s.notna()).all():
        return numbers.astype("float64")
    return s.astype(str).str.strip().str.lower().where(s.notna())


def seconds(s: pd.Series) -> np.ndarray | None:
    """A time column as numbers (dates become seconds), or None when some rows have no readable time."""
    if pd.api.types.is_numeric_dtype(s):
        t = s.astype(float)
    else:
        parsed = pd.to_datetime(s, errors="coerce", utc=True)
        t = (parsed - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    return t.to_numpy() if len(t) and np.isfinite(t).all() else None


def hour_features(s: pd.Series) -> pd.DataFrame:
    """Time of day on a 24-hour circle, when the time column holds dates with a clock time."""
    t = None if pd.api.types.is_numeric_dtype(s) else seconds(s)
    if t is None or len(np.unique(t % 86_400)) < 24:
        return pd.DataFrame(index=s.index)
    angle = t % 86_400 / 86_400 * 2 * np.pi
    return pd.DataFrame({"time of day (sine)": np.sin(angle), "time of day (cosine)": np.cos(angle)}, index=s.index)


def history_features(groups: pd.DataFrame, time: np.ndarray, amount: np.ndarray | None) -> pd.DataFrame:
    """Signals per row from earlier rows with the same value in each column of ``groups``.

    ``time`` is numeric and may be in any order; rows at the same time keep their file order.
    """
    order = np.argsort(time, kind="stable")
    t = pd.Series(np.asarray(time, dtype=float)[order])
    span = float(t.iloc[-1] - t.iloc[0]) if len(t) else 0.0
    log_amount = None if amount is None else pd.Series(np.log1p(np.clip(np.nan_to_num(amount[order]), 0, None)))
    out: dict[str, np.ndarray] = {}
    for c in groups.columns:
        codes = pd.Series(pd.factorize(group_keys(groups[c]).iloc[order])[0])
        codes = codes.where(codes >= 0, -1 - np.arange(len(codes)))  # a blank is nobody's earlier payment
        earlier = codes.groupby(codes).cumcount()
        cols = {f"{c}: earlier payments": np.log1p(earlier.clip(upper=COUNT_CAP))}
        for lag, name in ((1, "last payment"), (5, "fifth last payment")):
            cols[f"{c}: time since {name}"] = np.log1p((t - t.groupby(codes).shift(lag)).fillna(span).clip(lower=0))
        if log_amount is not None:
            by = log_amount.groupby(codes)
            usual = (by.cumsum() - log_amount) / earlier.where(earlier > 0)
            cols[f"{c}: amount against usual"] = (log_amount - usual).fillna(0.0)
            cols[f"{c}: amount against highest"] = (log_amount - by.cummax().groupby(codes).shift(1)).fillna(0.0)
        for name, v in cols.items():
            back = np.empty(len(order))
            back[order] = v.to_numpy(dtype=float)
            out[name] = back
    return pd.DataFrame(out, index=groups.index)
