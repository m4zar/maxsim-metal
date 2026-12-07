"""Time the documented Sentence Transformers example against its PyTorch scorer.

The documented example scores one query against two documents in each dtype. Each arm is
warmed up (3 calls), then timed over 31 calls with a median reported per arm and dtype. The
first Metal call is cold: it compiles the shader and runs the layout probe, so it is timed
separately and reported as a note rather than mixed into the steady-state medians.

The measured medians, score differences, and cold latency are written to
``benchmarks/results/example_comparison.json`` so the documented table is backed by a
versioned, reproducible result file.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import torch
from sentence_transformers import MultiVectorEncoder
from sentence_transformers.multi_vector_encoder.scoring.colbert import _MaxSimScorer
from transformers import KernelConfig

# Model and kernel lookup are public/read-only; never attach a cached Hub credential.
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

WARMUP = 3
RUNS = 31
DTYPES = (("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16))
RESULT_PATH = Path(__file__).resolve().parent / "results" / "example_comparison.json"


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


def median_ms(function):
    times = []
    for _ in range(RUNS):
        torch.mps.synchronize()
        start = time.perf_counter()
        function()
        torch.mps.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def main():
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is required")
    model = MultiVectorEncoder("lightonai/mLateOn", device="mps")
    query = model.encode_query(["What is the capital of France?"])
    documents = model.encode_document(
        ["Paris is the capital of France.", "Berlin is the capital of Germany."]
    )
    config = KernelConfig(
        {
            "STMaxSim": {
                "mps": ("m4zar/maxsim-metal:MaxSim", {"version": 0, "trust_remote_code": True})
            }
        }
    )
    scorers = {"pytorch": _MaxSimScorer(None), "metal": _MaxSimScorer(config)}

    # The first Metal call is cold: shader compilation and the layout probe dominate it.
    fp32_queries = [embedding.to(torch.float32) for embedding in query]
    fp32_docs = [embedding.to(torch.float32) for embedding in documents]
    torch.mps.synchronize()
    start = time.perf_counter()
    scorers["metal"](fp32_queries, fp32_docs)
    torch.mps.synchronize()
    cold_ms = (time.perf_counter() - start) * 1000

    dtypes = {}
    for name, dtype in DTYPES:
        queries = [embedding.to(dtype) for embedding in query]
        docs = [embedding.to(dtype) for embedding in documents]
        for _ in range(WARMUP):
            for scorer in scorers.values():
                scorer(queries, docs)
            torch.mps.synchronize()
        medians = {
            arm: median_ms(lambda scorer=scorer: scorer(queries, docs))
            for arm, scorer in scorers.items()
        }
        difference = (scorers["pytorch"](queries, docs) - scorers["metal"](queries, docs)).abs().max().item()
        dtypes[name] = {
            "pytorch_ms": medians["pytorch"],
            "metal_ms": medians["metal"],
            "max_score_difference": difference,
        }
        print(
            f"{name}: pytorch {medians['pytorch']:.3f} ms, metal {medians['metal']:.3f} ms, "
            f"maximum score difference {difference:.12g}"
        )
    print(f"cold first Metal call (includes shader compile): {cold_ms:.3f} ms")

    result = {
        "env": environment(),
        "method": (
            "Score the documented query and two document texts through the STMaxSim scorer. "
            "3 warm-up calls, then medians of 31 timed calls per arm and dtype. The first "
            "Metal call is cold (shader compile and layout probe) and reported separately."
        ),
        "command": "HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python benchmarks/example_comparison.py",
        "warmup": WARMUP,
        "runs": RUNS,
        "cold_ms": cold_ms,
        "dtypes": dtypes,
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(result, indent=1) + "\n")
    print(f"Wrote {RESULT_PATH}")


if __name__ == "__main__":
    main()
