"""Benchmark the quantum layer on CPU vs GPU simulators ("same code, different target").

Times one forward + backward pass of the VQC for a growing number of qubits on every
available PennyLane device and writes a CSV (and a PNG plot when matplotlib is present)::

    python -m src.benchmark --qubits 4 8 12 16 20 --devices default.qubit lightning.qubit lightning.gpu
    # statevector scaling on NVIDIA CUDA-Q, forward pass only, up to 28 qubits:
    python -m src.benchmark --forward_only --batch 1 --qubits 16 20 24 28 --devices cudaq.cpu cudaq.nvidia
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch

from .model import build_qlayer

CPU_DEVICES = {"default.qubit", "lightning.qubit", "cudaq.cpu"}


def time_layer(device: str, n_qubits: int, n_layers: int, batch: int, repeats: int,
               forward_only: bool = False) -> float:
    """Median seconds for one forward (+ backward unless ``forward_only``) pass."""
    layer = build_qlayer(n_qubits, n_layers, "strong", "auto", device)
    if device == "cudaq.nvidia" and getattr(layer, "target", "") != "nvidia":
        raise RuntimeError("no NVIDIA GPU available for CUDA-Q (fell back to CPU)")
    x = torch.rand(batch, n_qubits) * torch.pi

    def step() -> None:
        if forward_only:
            with torch.no_grad():
                layer(x)
        else:
            layer.zero_grad()
            layer(x).sum().backward()

    step()  # warm-up (device init, JIT compilation)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        step()
        times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--qubits", type=int, nargs="+", default=[4, 8, 12, 16])
    parser.add_argument("--devices", nargs="+",
                        default=["default.qubit", "lightning.qubit", "lightning.gpu", "cudaq.nvidia"])
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max_cpu_qubits", type=int, default=24,
                        help="skip CPU devices above this size (they get very slow)")
    parser.add_argument("--forward_only", action="store_true",
                        help="time inference only (use for large qubit counts / CUDA-Q scaling)")
    parser.add_argument("--output_dir", default="outputs")
    args = parser.parse_args(argv)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for device in args.devices:
        for n in args.qubits:
            if device in CPU_DEVICES and n > args.max_cpu_qubits:
                print(f"{device:16s} {n:3d} qubits  skipped (above --max_cpu_qubits)")
                continue
            try:
                sec = time_layer(device, n, args.n_layers, args.batch, args.repeats, args.forward_only)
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
        ax.plot(*zip(*pts, strict=True), marker="o", label=device)
    ax.set(xlabel="qubits", ylabel=("seconds per forward" if args.forward_only else "seconds per forward+backward") + " (log)", yscale="log",
           title="QuantumWallop VQC: CPU vs GPU simulators")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "benchmark.png", dpi=120)
    print("wrote", out / "benchmark.png")


if __name__ == "__main__":
    main()
