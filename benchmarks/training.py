"""Forward plus backward on the Sentence Transformers contrastive shapes, kernel against PyTorch.

The training paragraph of the README comes from this script. PyTorch scoring is the layer's
own reference formulation. Run from a checkout that includes the build directory:

    python benchmarks/training.py

Requires torch and kernels. One process, interleaved, rotating arm order, medians of 31
runs, peak memory above the inputs.
"""

from __future__ import annotations

import functools
import gc
import statistics
import time
from pathlib import Path

import torch
from kernels import get_local_kernel

CASES = [
    ("contrastive, 32 queries against 32 documents", 32, 32, 32, 190),
    ("cached, 32 queries against 256 documents", 32, 256, 32, 220),
]
DIM = 128
RUNS = 31
WARMUP = 3


def make_inputs(queries, documents, query_tokens, document_tokens):
    generator = torch.Generator().manual_seed(11)
    a = torch.nn.functional.normalize(torch.randn(queries, query_tokens, DIM, generator=generator), dim=-1).to(
        "mps", torch.float32
    )
    b = torch.nn.functional.normalize(torch.randn(documents, document_tokens, DIM, generator=generator), dim=-1).to(
        "mps", torch.float32
    )
    q_lengths = torch.randint(max(1, query_tokens // 2), query_tokens + 1, (queries,), generator=generator)
    d_lengths = torch.randint(max(1, document_tokens // 3), document_tokens + 1, (documents,), generator=generator)
    am = torch.arange(query_tokens)[None] < q_lengths[:, None]
    bm = torch.arange(document_tokens)[None] < d_lengths[:, None]
    return a, b, am.to("mps"), bm.to("mps")


def median_ms(times):
    return statistics.median(times)


def peak_mib(function):
    gc.collect()
    torch.mps.synchronize()
    torch.mps.empty_cache()
    base = torch.mps.current_allocated_memory()
    torch.accelerator.reset_peak_memory_stats()
    function()
    torch.mps.synchronize()
    return (max(torch.accelerator.max_memory_allocated(), base) - base) / 2**20


def main():
    kernel = get_local_kernel(Path(__file__).resolve().parents[1]).layers
    for label, queries, documents, query_tokens, document_tokens in CASES:
        runs = {}
        for arm in ("pytorch", "kernel"):
            a, b, am, bm = make_inputs(queries, documents, query_tokens, document_tokens)
            a.requires_grad_()
            b.requires_grad_()
            score = kernel.MaxSim() if arm == "kernel" else functools.partial(kernel._reference, pairwise=False)

            def run(score=score, a=a, b=b, am=am, bm=bm):
                torch.autograd.grad(score(a, b, am, bm).sum(), (a, b))

            for _ in range(WARMUP):
                run()
            runs[arm] = run
        times = {arm: [] for arm in runs}
        for repetition in range(RUNS):
            order = tuple(runs) if repetition % 2 == 0 else tuple(reversed(runs))
            for arm in order:
                torch.mps.synchronize()
                start = time.perf_counter()
                runs[arm]()
                torch.mps.synchronize()
                times[arm].append((time.perf_counter() - start) * 1000)
        results = {arm: median_ms(times[arm]) for arm in runs}
        peaks = {arm: peak_mib(runs[arm]) for arm in runs}
        speedup = results["pytorch"] / results["kernel"]
        print(
            f"{label}: pytorch {results['pytorch']:.3f} ms, kernel {results['kernel']:.3f} ms "
            f"({speedup:.1f}x), peak pytorch {peaks['pytorch']:.1f} MiB, kernel {peaks['kernel']:.1f} MiB"
        )
        del runs, times
        gc.collect()
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
