"""Measure the pilot models on public data that names its customers (README, "Customer history").

Groups of whole customers are cut from the file, up to about 50,000 rows each, so each run is like one company's
export and no customer appears in two groups::

    python scripts/history_benchmark.py fraudTrain.csv --customer cc_num --label is_fraud --time trans_date_trans_time \\
        --drop unix_time --groups 2 3 4 5 6 7           # Sparkov
    python scripts/history_benchmark.py bs140513_032310.csv --customer customer --label fraud --time step --groups 2 3 4 5

Both datasets are simulated. Groups 0 and 1 were used to choose the settings.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.pilot import run_pilot

GROUP_ROWS = 50_000


def customer_group(df: pd.DataFrame, customer: str, time: str, group: int) -> pd.DataFrame:
    """Every row of one group of customers (shuffled once, the same way each time), latest 50,000 rows."""
    order = np.random.default_rng(0).permutation(df[customer].unique())
    group_of = df.groupby(customer).size().reindex(order).cumsum() // GROUP_ROWS
    rows = df[df[customer].isin(group_of.index[group_of == group])]
    return rows.sort_values(time, kind="stable").tail(GROUP_ROWS).reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("csv")
    for name in ("customer", "label", "time"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--drop", nargs="*", default=[])
    p.add_argument("--groups", nargs="*", type=int, default=[2, 3, 4, 5])
    a = p.parse_args()
    df = pd.read_csv(a.csv).drop(columns=a.drop)
    for g in a.groups:
        r = run_pilot(customer_group(df, a.customer, a.time, g), a.label, a.time)
        for name, m in r.models.items():
            print(f"group {g} | {name} | top 1%: {m['1%']['caught']} of {r.fraud_test} | PR-AUC {m['pr_auc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
