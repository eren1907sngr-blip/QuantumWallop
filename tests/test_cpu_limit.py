"""Thread count on servers that allow only part of the machine's CPUs."""

from __future__ import annotations

import os

import pytest

from src.cpu_limit import allowed_cpus, limit_threads


@pytest.fixture(autouse=True)
def clean_env(monkeypatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "")  # restored afterwards, whatever the function sets
    monkeypatch.delenv("RENDER", raising=False)


@pytest.mark.parametrize("text, cpus, threads", [("10000 100000", 0.1, 1), ("100000 100000", 1.0, 1),
                                                 ("max 100000", None, None), ("garbage", None, None)])
def test_cgroup_v2(tmp_path, text: str, cpus: float | None, threads: int | None) -> None:
    (tmp_path / "cpu.max").write_text(text + "\n")
    assert allowed_cpus(tmp_path) == cpus
    assert limit_threads(tmp_path) == threads
    assert os.environ["OMP_NUM_THREADS"] == (str(threads) if threads else "")


def test_cgroup_v1_and_no_cgroup(tmp_path, monkeypatch) -> None:
    assert allowed_cpus(tmp_path) is None and limit_threads(tmp_path) is None
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
    (tmp_path / "cpu" / "cpu.cfs_quota_us").write_text("-1\n")
    assert allowed_cpus(tmp_path) is None  # -1 means no limit
    monkeypatch.setenv("RENDER", "true")
    assert limit_threads(tmp_path) == 1


def test_an_explicit_setting_wins(tmp_path, monkeypatch) -> None:
    (tmp_path / "cpu.max").write_text("10000 100000")
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    assert limit_threads(tmp_path) is None and os.environ["OMP_NUM_THREADS"] == "3"
