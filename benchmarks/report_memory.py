"""Reproduce the three-arm MPS memory table from the recorded PICO protocol."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import subprocess
import sys
import threading
from importlib.metadata import version
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import KernelConfig

LQ, DIM = 32, 128
MIB = 2**20

MAIN_COMMIT = "0ca75d3020649caa9ac4d46490141f2d74a8d33d"
PR4523_COMMIT = "b787b402f2883bad52e99573b82e757c3887492c"
METHOD = (
    "FP32 forward and backward through Sentence Transformers' _MaxSimScorer, padded masks, "
    "allocator peak above live inputs (op_mib). Medians of 3 rounds. Lq=32, dim=128."
)


def _run(*command: str) -> str:
    return subprocess.run(command, check=False, capture_output=True, text=True).stdout.strip()


def environment() -> dict:
    battery = _run("pmset", "-g", "batt")
    power = "AC" if "AC Power" in battery else "Battery"
    powermode = next(
        (
            line.split()[-1]
            for line in _run("pmset", "-g", "custom").splitlines()
            if line.strip().startswith("powermode")
        ),
        None,
    )
    if powermode:
        power = f"{power}, powermode {powermode}"
    return {
        "chip": _run("sysctl", "-n", "machdep.cpu.brand_string"),
        "macos": _run("sw_vers", "-productVersion"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "kernels": version("kernels"),
        "sentence_transformers": version("sentence-transformers"),
        "transformers": version("transformers"),
        "power": power,
    }


class OpPeak(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.peak = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        torch.mps.synchronize()
        self.peak = max(self.peak, torch.mps.current_allocated_memory())
        return output


class AsyncPeak:
    def __enter__(self):
        torch.mps.synchronize()
        self.peak = torch.mps.current_allocated_memory()
        self.stop = False
        self.switch = sys.getswitchinterval()
        sys.setswitchinterval(1e-5)
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def _sample(self):
        while not self.stop:
            self.peak = max(self.peak, torch.mps.current_allocated_memory())

    def __exit__(self, *exc):
        torch.mps.synchronize()
        self.stop = True
        self.thread.join()
        sys.setswitchinterval(self.switch)
        self.peak = max(self.peak, torch.mps.current_allocated_memory())


def make_inputs(q, n, ld):
    generator = torch.Generator().manual_seed(0)
    a = torch.nn.functional.normalize(torch.randn(q, LQ, DIM, generator=generator), dim=-1).to("mps")
    b = torch.nn.functional.normalize(torch.randn(n, ld, DIM, generator=generator), dim=-1).to("mps")
    q_lengths = torch.randint(LQ // 2, LQ + 1, (q,), generator=generator)
    d_lengths = torch.randint(ld // 3, ld + 1, (n,), generator=generator)
    d_lengths[0] = ld
    a_mask = (torch.arange(LQ)[None] < q_lengths[:, None]).to("mps")
    b_mask = (torch.arange(ld)[None] < d_lengths[:, None]).to("mps")
    return a, b, a_mask, b_mask


def measure(function, rounds):
    op_peaks, async_peaks = [], []
    for _ in range(rounds):
        for kind in ("op", "async"):
            gc.collect()
            torch.mps.synchronize()
            torch.mps.empty_cache()
            baseline = torch.mps.current_allocated_memory()
            if kind == "op":
                with OpPeak() as tracker:
                    output = function()
                torch.mps.synchronize()
                op_peaks.append((max(tracker.peak, torch.mps.current_allocated_memory()) - baseline) / MIB)
            else:
                with AsyncPeak() as tracker:
                    output = function()
                async_peaks.append((tracker.peak - baseline) / MIB)
            del output
    return statistics.median(op_peaks), statistics.median(async_peaks)


def scorer(arm, source):
    if source:
        sys.path.insert(0, str(Path(source)))
    from sentence_transformers.multi_vector_encoder.scoring.colbert import _MaxSimScorer

    if arm == "kernel":
        config = KernelConfig(
            {
                "STMaxSim": {"mps": ("m4zar/maxsim-metal:MaxSim", {"version": 0, "trust_remote_code": True})},
                "STMaxSimPairwise": {
                    "mps": ("m4zar/maxsim-metal:MaxSimPairwise", {"version": 0, "trust_remote_code": True})
                },
            }
        )
        return _MaxSimScorer(config)
    return _MaxSimScorer(None)


def consolidate(in_dir: Path, out: Path) -> None:
    """Merge the three per-arm outputs into the single ``memory.json`` result file."""
    arms = {}
    for name in ("main", "pr4523", "kernel"):
        path = in_dir / f"memory-{name}.json"
        data = json.loads(path.read_text())
        if data.get("arm") != name:
            raise SystemExit(f"{path} is not the {name} arm (arm={data.get('arm')!r})")
        arms[name] = data["rows"]
    result = {
        "env": environment(),
        "method": METHOD,
        "command": (
            "python benchmarks/report_memory.py --arm main --st-source <st-main-checkout> "
            "--out memory-main.json; python benchmarks/report_memory.py --arm pr4523 "
            "--st-source <st-pr4523-checkout> --out memory-pr4523.json; "
            "python benchmarks/report_memory.py --arm kernel --out memory-kernel.json; "
            "python benchmarks/report_memory.py --consolidate --in-dir . "
            "--out benchmarks/results/memory.json"
        ),
        "main_commit": MAIN_COMMIT,
        "pr4523_commit": PR4523_COMMIT,
        "kernel_arm": "m4zar/maxsim-metal version=0",
        "arms": arms,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"Wrote consolidated memory result to {out}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("main", "pr4523", "kernel"))
    parser.add_argument("--st-source", help="Sentence Transformers checkout for the selected PyTorch arm")
    parser.add_argument("--out", type=Path, help="per-arm output, or the consolidated output with --consolidate")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--consolidate",
        action="store_true",
        help="merge memory-main.json, memory-pr4523.json and memory-kernel.json from --in-dir into --out",
    )
    parser.add_argument("--in-dir", type=Path, help="directory holding the three per-arm outputs")
    args = parser.parse_args()
    if args.consolidate:
        if not (args.in_dir and args.out):
            parser.error("--consolidate requires --in-dir and --out")
        consolidate(args.in_dir, args.out)
        return
    if not args.arm:
        parser.error("--arm is required unless --consolidate is set")
    if not args.out:
        parser.error("--out is required unless --consolidate is set")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is required")
    if args.arm != "kernel" and not args.st_source:
        parser.error("--st-source is required for a PyTorch arm")

    operation = scorer(args.arm, args.st_source)
    rows = []
    for q, n, ld in ((16, 5000, 512), (16, 1000, 180)):
        a, b, a_mask, b_mask = make_inputs(q, n, ld)
        x, y = a.detach().clone().requires_grad_(), b.detach().clone().requires_grad_()

        def train():
            x.grad = y.grad = None
            operation(x, y, a_mask, b_mask).sum().backward()

        with torch.enable_grad():
            operation._get_operations(torch.device("mps"))
        op_mib, async_mib = measure(train, args.rounds)
        row = {"q": q, "n": n, "ld": ld, "lq": LQ, "dim": DIM, "dtype": "fp32", "masks": "padded", "op_mib": op_mib, "async_mib": async_mib}
        rows.append(row)
        print(json.dumps(row), flush=True)
        del x, y, a, b, a_mask, b_mask
        gc.collect()
        torch.mps.synchronize()
        torch.mps.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"arm": args.arm, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
