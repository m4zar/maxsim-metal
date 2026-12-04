"""Interleaved synthetic inference, scaling, and function-level training benchmarks."""

# ruff: noqa: I001, RUF100

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

import torch  # pyright: ignore[reportMissingImports]

from report_harness import (  # pyright: ignore[reportMissingImports]
    DTYPES,
    ROOT,
    block_preflight,
    environment,
    interleaved,
    load_arms,
    peak_mib,
)

INFERENCE_CASES = [
    ("rerank_100", 1, 100, 32, 180, 96),
    ("single_query_1000", 1, 1_000, 32, 180, 96),
    ("batch_16x1000", 16, 1_000, 32, 180, 96),
    ("large_corpus_16x10000", 16, 10_000, 32, 180, 96),
    ("long_documents_4x2000", 4, 2_000, 32, 512, 96),
]
SCALING_CASES = [
    ("documents_1000", 4, 1_000, 32, 180, 96),
    ("documents_2000", 4, 2_000, 32, 180, 96),
    ("documents_10000", 4, 10_000, 32, 180, 96),
    ("length_90", 4, 2_000, 32, 90, 96),
    ("length_180", 4, 2_000, 32, 180, 96),
    ("length_512", 4, 2_000, 32, 512, 96),
    ("dimension_64", 4, 2_000, 32, 180, 64),
    ("dimension_96", 4, 2_000, 32, 180, 96),
    ("dimension_128", 4, 2_000, 32, 180, 128),
    ("dimension_256", 4, 2_000, 32, 180, 256),
    ("queries_1", 1, 2_000, 32, 180, 96),
    ("queries_4", 4, 2_000, 32, 180, 96),
    ("queries_16", 16, 2_000, 32, 180, 96),
]
TRAINING_CASES = [
    ("official_contrastive", 32, 32, 32, 190, 128),
    ("official_cached_contrastive", 32, 256, 32, 220, 128),
]
SMALL_TRAINING_CASES = [
    ("small_1x100", 1, 100, 32, 180, 128),
    ("small_8x64", 8, 64, 32, 180, 128),
]
HEAVY_TRAINING_CASES = [("heavy_16x5000x512", 16, 5_000, 32, 512, 128)]


def make_inputs(q, n, lq, ld, dim, dtype, seed=0):
    generator = torch.Generator().manual_seed(seed)
    a = torch.nn.functional.normalize(
        torch.randn(q, lq, dim, generator=generator), dim=-1
    ).to(dtype)
    b = torch.nn.functional.normalize(
        torch.randn(n, ld, dim, generator=generator), dim=-1
    ).to(dtype)
    q_lengths = torch.randint(max(1, lq // 2), lq + 1, (q,), generator=generator)
    d_lengths = torch.randint(max(1, ld // 3), ld + 1, (n,), generator=generator)
    d_lengths[0] = ld
    am = torch.arange(lq)[None] < q_lengths[:, None]
    bm = torch.arange(ld)[None] < d_lengths[:, None]
    return a, b, am, bm


def run_case(arms, q, n, lq, ld, dim, dtype, runs=7, rounds=3, training=False, seed=11):
    a, b, am, bm = (
        tensor.to("mps") for tensor in make_inputs(q, n, lq, ld, dim, dtype, seed)
    )
    with torch.no_grad():
        outputs = {name: arms.public[name](a, b, am, bm) for name in arms.public}
    row = {
        "q": q,
        "n": n,
        "lq": lq,
        "ld": ld,
        "dim": dim,
        "dtype": next(name for name, value in DTYPES.items() if value == dtype),
        "masks": "variable_padding",
        "b_equals_main": bool(torch.equal(outputs["main"], outputs["b"])),
        "metal_max_abs_diff": float((outputs["metal"] - outputs["main"]).abs().max()),
        "times": {},
        "peaks_mib": {},
    }
    del outputs

    if not training:
        functions = {
            name: (lambda fn=fn, a=a, b=b, am=am, bm=bm: _inference(fn, a, b, am, bm))
            for name, fn in arms.public.items()
        }
        row["times"]["inference"] = interleaved(functions, runs)
        row["peaks_mib"]["inference"] = {
            name: peak_mib(fn, rounds) for name, fn in functions.items()
        }
    else:
        x = a.detach().clone().requires_grad_()
        y = b.detach().clone().requires_grad_()
        graphs = {name: fn(x, y, am, bm) for name, fn in arms.public.items()}
        losses = {name: scores.sum() for name, scores in graphs.items()}
        forward = {
            name: (lambda fn=fn, x=x, y=y, am=am, bm=bm: _forward(fn, x, y, am, bm))
            for name, fn in arms.public.items()
        }
        backward = {
            name: (
                lambda loss=loss, x=x, y=y: torch.autograd.grad(
                    loss, (x, y), retain_graph=True
                )
            )
            for name, loss in losses.items()
        }
        forward_backward = {
            name: (
                lambda fn=fn, x=x, y=y, am=am, bm=bm: _forward_backward(
                    fn, x, y, am, bm
                )
            )
            for name, fn in arms.public.items()
        }
        for mode, functions in (
            ("forward", forward),
            ("backward", backward),
            ("forward_backward", forward_backward),
        ):
            row["times"][mode] = interleaved(functions, runs)

        backward_memory = {
            name: (lambda loss=loss, x=x, y=y: persistent_backward(loss, x, y))
            for name, loss in losses.items()
        }
        forward_backward_memory = {
            name: (
                lambda fn=fn, x=x, y=y, am=am, bm=bm: _forward_backward_persistent(
                    fn, x, y, am, bm
                )
            )
            for name, fn in arms.public.items()
        }
        row["memory_protocol"] = "above inputs and persistent leaf gradients"
        row["peaks_mib"]["forward"] = {
            name: peak_mib(fn, rounds) for name, fn in forward.items()
        }
        for mode, functions in (
            ("backward", backward_memory),
            ("forward_backward", forward_backward_memory),
        ):
            for fn in functions.values():
                fn()  # Allocate persistent gradient leaves before the baseline.
            row["peaks_mib"][mode] = {
                name: peak_mib(fn, rounds) for name, fn in functions.items()
            }
        del graphs, losses, x, y
    del a, b, am, bm
    gc.collect()
    torch.mps.empty_cache()
    return row


def _inference(fn, a, b, am, bm):
    with torch.no_grad():
        fn(a, b, am, bm)


def _forward(fn, x, y, am, bm):
    fn(x, y, am, bm)


def _forward_backward(fn, x, y, am, bm):
    torch.autograd.grad(fn(x, y, am, bm).sum(), (x, y))


def persistent_backward(loss, x, y):
    loss.backward(retain_graph=True)


def _forward_backward_persistent(fn, x, y, am, bm):
    persistent_backward(fn(x, y, am, bm).sum(), x, y)


def run_suite(suite, runs, rounds):
    if suite == "inference":
        return [
            (case, dtype) for case in INFERENCE_CASES for dtype in DTYPES.values()
        ], False
    if suite == "scaling":
        return [(case, torch.float32) for case in SCALING_CASES], False
    if suite == "training":
        cases = [(case, dtype) for case in TRAINING_CASES for dtype in DTYPES.values()]
        cases += [(case, torch.float32) for case in SMALL_TRAINING_CASES]
        return cases, True
    if suite == "heavy":
        return [
            (case, dtype)
            for case in HEAVY_TRAINING_CASES
            for dtype in (torch.float32, torch.float16)
        ], True
    raise ValueError(suite)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite", choices=["inference", "scaling", "training", "heavy"], required=True
    )
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    arms = load_arms()
    cases, training = run_suite(args.suite, args.runs, args.rounds)
    result = {
        "env": environment(),
        "suite": args.suite,
        "runs": args.runs,
        "rounds": args.rounds,
        "rows": [],
    }
    for (label, q, n, lq, ld, dim), dtype in cases:
        block_preflight(
            f"{args.suite} {label} {dtype}",
            args.out.parent / "machine.log",
        )
        row = run_case(arms, q, n, lq, ld, dim, dtype, args.runs, args.rounds, training)
        row["label"] = label
        result["rows"].append(row)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1))
        print(
            json.dumps({"done": label, "dtype": row["dtype"], "times": row["times"]}),
            flush=True,
        )
    result["env"]["load_average_after"] = os.getloadavg()
    args.out.write_text(json.dumps(result, indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
