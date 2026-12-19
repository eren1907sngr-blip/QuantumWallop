"""Cloud data loading and preprocessing for QuantumFraudNet.

Datasets are streamed from the cloud (OpenML or Hugging Face Hub) and cached by the
loader library itself; nothing has to be downloaded by hand. Preprocessing:

1. optional stratified subsample (fraud data is large and very imbalanced),
2. stratified train / val / test split,
3. ``StandardScaler`` fitted on the training split only,
4. optional PCA down to ``n_qubits`` components (or keep all features and let the
   model's classical encoder act as a learned linear bottleneck).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import fetch_openml, make_classification
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class DataBundle:
    """Preprocessed splits plus the fitted transforms needed for inference."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    pca: PCA | None = None
    feature_names: list[str] = field(default_factory=list)

    @property
    def n_features(self) -> int:
        return int(self.X_train.shape[1])

    @property
    def pos_weight(self) -> float:
        """negatives / positives in the training split, for ``BCEWithLogitsLoss``."""
        pos = float(self.y_train.sum())
        return float((len(self.y_train) - pos) / max(pos, 1.0))


def _load_openml(openml_id: int, label_column: str) -> tuple[pd.DataFrame, pd.Series]:
    ds = fetch_openml(data_id=openml_id, as_frame=True, parser="auto")
    frame = ds.frame
    target_col = label_column if label_column in frame.columns else ds.target.name
    y = frame[target_col].astype(str).isin({"1", "True", "true", "fraud"}).astype(int)
    X = frame.drop(columns=[target_col]).select_dtypes(include=[np.number])
    return X, y


def _load_hf(dataset_id: str, label_column: str) -> tuple[pd.DataFrame, pd.Series]:
    from datasets import load_dataset  # imported lazily: optional heavy dependency

    df = load_dataset(dataset_id, split="train").to_pandas()
    y = df[label_column].astype(int)
    X = df.drop(columns=[label_column]).select_dtypes(include=[np.number])
    return X, y


def _load_synthetic(n_samples: int = 5000, n_features: int = 30, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    """Imbalanced synthetic stand-in (~2% positives) for offline tests and demos."""
    X, y = make_classification(
        n_samples=n_samples, n_features=n_features, n_informative=8, n_redundant=4,
        weights=[0.98, 0.02], class_sep=1.5, random_state=seed,
    )
    cols = [f"f{i}" for i in range(n_features)]
    return pd.DataFrame(X, columns=cols), pd.Series(y, name="Class")


def load_raw(cfg: dict[str, Any], seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    """Load features ``X`` and binary labels ``y`` from the configured cloud source."""
    source = cfg.get("source", "openml")
    if source == "openml":
        return _load_openml(int(cfg["openml_id"]), cfg.get("label_column", "Class"))
    if source == "hf":
        if not cfg.get("hf_dataset"):
            raise ValueError("data.source=hf requires data.hf_dataset to be set")
        return _load_hf(cfg["hf_dataset"], cfg.get("label_column", "Class"))
    if source == "synthetic":
        return _load_synthetic(seed=seed)
    raise ValueError(f"Unknown data source: {source!r}")


def preprocess(
    X: pd.DataFrame,
    y: pd.Series,
    n_qubits: int,
    reduction: str = "pca",
    test_size: float = 0.15,
    val_size: float = 0.15,
    max_samples: int = 0,
    seed: int = 42,
) -> DataBundle:
    """Subsample, split (stratified), scale and optionally PCA-reduce the data."""
    X_np = X.to_numpy(dtype=np.float32)
    y_np = y.to_numpy(dtype=np.float32)

    if max_samples and len(y_np) > max_samples:
        X_np, _, y_np, _ = train_test_split(
            X_np, y_np, train_size=max_samples, stratify=y_np, random_state=seed)

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X_np, y_np, test_size=test_size, stratify=y_np, random_state=seed)
    rel_val = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=rel_val, stratify=y_tmp, random_state=seed)

    scaler = StandardScaler().fit(X_train)
    X_train, X_val, X_test = (scaler.transform(a) for a in (X_train, X_val, X_test))

    pca: PCA | None = None
    if reduction == "pca":
        pca = PCA(n_components=n_qubits, random_state=seed).fit(X_train)
        X_train, X_val, X_test = (pca.transform(a) for a in (X_train, X_val, X_test))
    elif reduction != "none":
        raise ValueError(f"Unknown reduction: {reduction!r}")

    return DataBundle(
        X_train.astype(np.float32), y_train, X_val.astype(np.float32), y_val,
        X_test.astype(np.float32), y_test, scaler, pca, list(X.columns),
    )


def load_data(data_cfg: dict[str, Any], n_qubits: int, seed: int = 42) -> DataBundle:
    """Convenience wrapper: ``load_raw`` + ``preprocess`` from a ``data`` config section."""
    X, y = load_raw(data_cfg, seed=seed)
    return preprocess(
        X, y, n_qubits=n_qubits,
        reduction=data_cfg.get("reduction", "pca"),
        test_size=float(data_cfg.get("test_size", 0.15)),
        val_size=float(data_cfg.get("val_size", 0.15)),
        max_samples=int(data_cfg.get("max_samples", 0)),
        seed=seed,
    )


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    """Wrap numpy arrays in a ``DataLoader`` of float tensors."""
    ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float())
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)
