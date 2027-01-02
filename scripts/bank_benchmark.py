"""Does comparing a payment with the customer's habits help on real bank payments? (README, "Customer history")

Needs FraudNLP (https://github.com/pboulieris/FraudNLP): unpack its .rar with the password given in its README, then::

    python scripts/bank_benchmark.py "Fraud Detection with Natural Language Processing.pkl"
    python scripts/bank_benchmark.py FILE.pkl --same_block --seeds 0 1 2 3 4 5 6 7 8 9

The file is a pickle, which can run code when opened, so only the pandas and NumPy parts it needs are allowed.
"""

from __future__ import annotations

import argparse
import pickle
from ast import literal_eval
from pathlib import Path

import numpy as np
import pandas as pd

from src.pilot import COMBINED_NAME, build_result, classical_models, prepare_split, qnn_name, qnn_scores

HABITS = ["device_freq", "ip_freq", "beneficiary_freq", "application_freq"]
MODULES = {"numpy", "numpy.core.multiarray", "numpy.core.numeric", "pandas.core.indexes.base", "pandas.core.frame",
           "pandas.core.internals.managers", "pandas._libs.internals"}
NAMES = {"_reconstruct", "_new_Index", "DataFrame", "BlockManager", "ndarray", "dtype", "_frombuffer",
         "_unpickle_block", "Index"}


class FrameUnpickler(pickle.Unpickler):
    """Opens a pickled DataFrame and nothing else."""

    def find_class(self, module: str, name: str) -> type:
        if name == "Int64Index":  # pandas 1 name
            return pd.Index
        if (module, name) == ("builtins", "slice"):
            return slice
        if module in MODULES and name in NAMES:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"{module}.{name} is not allowed")


def load(path: Path) -> pd.DataFrame:
    """One numeric row per payment; the one row with broken times is dropped, as in the authors' notebook."""
    with path.open("rb") as f:
        raw = FrameUnpickler(f).load()
    raw = raw[raw.times.str[-1] == "]"].reset_index(drop=True)
    times, actions = raw.times.map(literal_eval), raw.actions.map(literal_eval)
    return pd.DataFrame({
        "amount": raw.Amount, "execution_time": raw.execution_time, "steps": times.map(len),
        "kinds_of_step": actions.map(lambda a: len({i for step in a for i in step})),
        "session_ms": times.map(sum), "mean_ms": times.map(np.mean), "std_ms": times.map(np.std),
        "first_ms": times.map(lambda t: t[1] if len(t) > 1 else 0), **{c: raw[c] for c in HABITS},
        "is_fraud": raw.is_fraud})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("pkl", type=Path)
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--same_block", action="store_true", help="only the first rows, up to the last fraud")
    a = p.parse_args()
    df = load(a.pkl)
    if a.same_block:
        df = df.iloc[:int(np.flatnonzero(df.is_fraud)[-1]) + 1]
    for seed in a.seeds:
        for title, frame in (("without", df.drop(columns=HABITS)), ("with", df)):
            s = prepare_split(frame, "is_fraud", None, 0.3, seed, max_rows=None)
            scores = {qnn_name(): qnn_scores(s, seed=seed)}
            for name, clf in classical_models(seed).items():
                scores[name] = clf.fit(s.X_train, s.y_train).predict_proba(s.X_test)[:, 1]
            r = build_result(s, scores)
            for name, m in r.models.items():
                if name == COMBINED_NAME or "Logistic" not in name:
                    print(f"seed {seed}, {title} customer comparison, {name}: "
                          f"{m['1%']['caught']}/{r.fraud_test} in the riskiest 1%, PR-AUC {m['pr_auc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
