"""Time the documented Sentence Transformers example against its PyTorch scorer.

The documented example scores one query against two documents in each dtype. Each arm is
warmed up (3 calls), then timed over 31 calls with a median reported per arm and dtype. The
first Metal call is cold: it compiles the shader and runs the layout probe, so it is timed
separately and reported as a note rather than mixed into the steady-state medians.
"""

from __future__ import annotations

import statistics
import time

import torch
from sentence_transformers import MultiVectorEncoder
from sentence_transformers.multi_vector_encoder.scoring.colbert import _MaxSimScorer
from transformers import KernelConfig

WARMUP = 3
RUNS = 31
DTYPES = (("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16))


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
        print(
            f"{name}: pytorch {medians['pytorch']:.3f} ms, metal {medians['metal']:.3f} ms, "
            f"maximum score difference {difference:.12g}"
        )
    print(f"cold first Metal call (includes shader compile): {cold_ms:.3f} ms")


if __name__ == "__main__":
    main()
