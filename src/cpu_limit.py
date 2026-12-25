"""Match the number of math threads to the CPU share a small server really has.

Free hosts show every core of the machine but allow only a slice of one (0.1 CPU, say). PyTorch and scikit-learn
then start one thread per core, and the threads spend the slice waiting for each other: under a 0.1 CPU limit a
QNN trained 14 times faster with one thread than with four. Call ``limit_threads`` before importing either
library. This module therefore imports only the standard library.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

CGROUP = Path("/sys/fs/cgroup")


def allowed_cpus(root: Path = CGROUP) -> float | None:
    """CPUs this container may use according to its cgroup (v2 or v1), or None when there is no limit."""
    try:
        if (root / "cpu.max").exists():
            quota, period = (root / "cpu.max").read_text().split()[:2]
        else:
            quota, period = ((root / "cpu" / f"cpu.cfs_{name}_us").read_text().strip() for name in ("quota", "period"))
        return float(quota) / float(period) if quota != "max" and float(quota) > 0 else None
    except (OSError, ValueError, ZeroDivisionError):
        return None


def limit_threads(root: Path = CGROUP) -> int | None:
    """Set ``OMP_NUM_THREADS`` to the allowed CPUs, rounded up. A value that is already set wins."""
    if os.environ.get("OMP_NUM_THREADS"):
        return None
    cpus = allowed_cpus(root)
    if cpus is None and os.environ.get("RENDER"):  # set on every Render server; its free plan has 0.1 CPU
        cpus = 1
    if cpus is None:
        return None
    threads = max(1, min(math.ceil(cpus), os.cpu_count() or 1))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    return threads
