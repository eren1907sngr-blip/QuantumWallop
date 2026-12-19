"""Benchmark the quantum layer on CPU vs GPU simulators ("same code, different target").

Times one forward + backward pass of the VQC for a growing number of qubits on every
available PennyLane device and writes a CSV (and a PNG plot when matplotlib is present)::

    python -m src.benchmark --qubits 4 8 12 16 20 --devices default.qubit lightning.qubit lightning.gpu
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch

from .model import build_qlayer


def time_layer(device: str, n_qubits: int, n_layers: int, batch: int, repeats: int) -> float:
    """Median seconds for one forward + backward pass through the quantum layer."""
    layer = build_qlayer(n_qubits, n_layers, "strong", "auto", device)
    x = torch.rand(batch, n_qubits) * torch.pi
    layer(x).sum().backward()  # warm-up (device init, compilation)
    times = []
    for _ in range(repeats):
        layer.zero_grad()
        t0 = time.perf_counter()
        layer(x).sum().backward()
        times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--qubits", type=int, nargs="+", default=[4, 8, 12, 16])
    parser.add_argument("--devices", nargs="+",
                        default=["default.qubit", "lightning.qubit", "lightning.gpu"])
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output_dir", default="outputs")
    args = parser.parse_args(argv)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for device in args.devices:
        for n in args.qubits:
            try:
                sec = time_layer(device, n, args.n_layers, args.batch, args.repeats)
            except Exception as exc:  # device unavailable or out of memory
                print(f"{device:16s} {n:3d} qubits  skipped ({type(exc).__name__}: {exc})"[:160])
                break
            rows.append({"device": device, "n_qubits": n, "seconds": sec})
            print(f"{device:16s} {n:3d} qubits  {sec:.4f} s")

    csv_path = out / "benchmark.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["device", "n_qubits", "seconds"])
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", csv_path)

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for device in dict.fromkeys(r["device"] for r in rows):
        pts = [(r["n_qubits"], r["seconds"]) for r in rows if r["device"] == device]
        ax.plot(*zip(*pts), marker="o", label=device)
    ax.set(xlabel="qubits", ylabel="seconds per forward+backward (log)", yscale="log",
           title="QuantumFraudNet VQC: CPU vs GPU simulators")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "benchmark.png", dpi=120)
    print("wrote", out / "benchmark.png")


if __name__ == "__main__":
    main()
