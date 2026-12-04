"""Shared, pinned three-arm MaxSim benchmark harness."""

from __future__ import annotations

import gc
import importlib.util
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import types
from importlib.metadata import version
from pathlib import Path

import torch  # pyright: ignore[reportMissingImports]

ROOT = Path(__file__).resolve().parents[1]
MAIN_SIMILARITY = Path(os.environ["MAXSIM_MAIN_SOURCE"]) / "sentence_transformers/util/similarity.py"
B_SIMILARITY = Path(os.environ["MAXSIM_B_SOURCE"]) / "sentence_transformers/util/similarity.py"
MAIN_COMMIT = "0ca75d3020649caa9ac4d46490141f2d74a8d33d"
B_COMMIT = "8870eb1c"
HUB_REVISION = "version=0"  # published v0; resolved immutable hash recorded at runtime
KERNEL_SOURCE_COMMIT = "published Hub version 0"
ARM_NAMES = ("main", "b", "metal")
MIB = 2**20
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def load_similarity(module_name: str, path: Path):
    """Load one pinned similarity.py without replacing the process's ST installation."""
    package = types.ModuleType(module_name)
    package.__path__ = [str(path.parents[2])]
    util = types.ModuleType(f"{module_name}.util")
    util.__path__ = [str(path.parent)]
    sys.modules[module_name] = package
    sys.modules[f"{module_name}.util"] = util
    tensor_name = f"{module_name}.util.tensor"
    tensor_spec = importlib.util.spec_from_file_location(
        tensor_name, path.parent / "tensor.py"
    )
    assert tensor_spec is not None and tensor_spec.loader is not None
    tensor = importlib.util.module_from_spec(tensor_spec)
    sys.modules[tensor_name] = tensor
    tensor_spec.loader.exec_module(tensor)
    spec = importlib.util.spec_from_file_location(
        f"{module_name}.util.similarity", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_arms():
    """Return direct chunk functions and public chunked callables sharing B's unchanged wrapper."""
    main = load_similarity("maxsim3way_main", MAIN_SIMILARITY)
    b = load_similarity("maxsim3way_b", B_SIMILARITY)
    import kernels

    kernel = kernels.get_kernel(  # type: ignore[attr-defined]
        "m4zar/maxsim-metal", version=0, trust_remote_code=True
    )
    metal = kernel.layers.MaxSim()
    direct = {
        "main": main._maxsim_score_documents,
        "b": b._maxsim_score_documents,
        "metal": metal,
    }

    def public(fn):
        def score(a, docs, a_mask=None, b_mask=None, chunk_elements=None):
            return b._maxsim(
                a,
                docs,
                a_mask,
                b_mask,
                chunk_elements,
                False,
                None,
                score_chunk=fn,
            )

        return score

    return types.SimpleNamespace(
        main_module=main,
        b_module=b,
        metal_kernel=kernel,
        direct=direct,
        public={name: public(fn) for name, fn in direct.items()},
    )


def rotating_order(names=ARM_NAMES, repetition=0):
    shift = repetition % len(names)
    return tuple(names[shift:] + names[:shift])


def summarize(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def sync():
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def interleaved(functions, runs=7, warmup=1):
    """Time in one process, rotating arm order per repetition; returned outputs are discarded."""
    for _ in range(warmup):
        for fn in functions.values():
            fn()
        sync()
    samples = {name: [] for name in functions}
    for repetition in range(runs):
        for name in rotating_order(tuple(functions), repetition):
            sync()
            start = time.perf_counter()
            functions[name]()
            sync()
            samples[name].append((time.perf_counter() - start) * 1000)
    return {name: summarize(values) for name, values in samples.items()}


def peak_mib(fn, rounds=3):
    """Allocator-counter peak above live inputs; no dispatch mode or sampling thread."""
    peaks = []
    for _ in range(rounds):
        gc.collect()
        sync()
        torch.mps.empty_cache()
        base = torch.mps.current_allocated_memory()
        torch.accelerator.reset_peak_memory_stats()
        fn()
        sync()
        peak = torch.accelerator.max_memory_allocated()
        peaks.append((max(peak, torch.mps.current_allocated_memory()) - base) / MIB)
    return summarize(peaks)


def retrieval_metrics(scores, qids, doc_ids, qrels, reference=None):
    scores = scores.detach().float().cpu()
    kmax = min(100, scores.shape[1])
    top = torch.topk(scores, kmax, dim=1).indices.tolist()
    ref_top = (
        None
        if reference is None
        else torch.topk(reference.detach().float().cpu(), kmax, dim=1).indices.tolist()
    )
    ndcgs, mrrs = [], []
    recalls = {1: [], 10: [], 100: []}
    for row, qid in zip(top, qids, strict=True):
        relevant = qrels[qid]
        gains = [relevant.get(doc_ids[index], 0) for index in row]
        ideal = sorted(relevant.values(), reverse=True)[:10]
        dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains[:10]))
        idcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(ideal))
        ndcgs.append(dcg / idcg if idcg else 0.0)
        first = next(
            (
                rank
                for rank, index in enumerate(row[:10], 1)
                if doc_ids[index] in relevant
            ),
            None,
        )
        mrrs.append(1 / first if first else 0.0)
        for k, values in recalls.items():
            cutoff = min(k, len(row))
            values.append(
                sum(doc_ids[index] in relevant for index in row[:cutoff])
                / max(len(relevant), 1)
            )
    result = {
        "ndcg@10": statistics.mean(ndcgs),
        "mrr@10": statistics.mean(mrrs),
        "recall@1": statistics.mean(recalls[1]),
        "recall@10": statistics.mean(recalls[10]),
        "recall@100": statistics.mean(recalls[100]),
    }
    if ref_top is not None:
        for k in (1, 10, 100):
            cutoff = min(k, len(top[0]))
            result[f"top{k}_overlap"] = statistics.mean(
                len(set(row[:cutoff]) & set(ref[:cutoff])) / cutoff
                for row, ref in zip(top, ref_top, strict=True)
            )
    return result


def environment():
    def run(*command):
        return subprocess.run(
            command, check=False, capture_output=True, text=True
        ).stdout.strip()

    return {
        "chip": run("sysctl", "-n", "machdep.cpu.brand_string"),
        "macos": run("sw_vers", "-productVersion"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "sentence_transformers": version("sentence-transformers"),
        "transformers": version("transformers"),
        "kernels": version("kernels"),
        "mps_device": torch.backends.mps.get_name(),
        "main_commit": MAIN_COMMIT,
        "b_commit": B_COMMIT,
        "hub_revision": HUB_REVISION,
        "kernel_source_commit": KERNEL_SOURCE_COMMIT,
        "main_similarity_sha256": subprocess.run(
            ["shasum", "-a", "256", str(MAIN_SIMILARITY)],
            check=True, capture_output=True, text=True
        ).stdout.split()[0],
        "pr_similarity_sha256": subprocess.run(
            ["shasum", "-a", "256", str(B_SIMILARITY)],
            check=True, capture_output=True, text=True
        ).stdout.split()[0],
        "load_average_before": os.getloadavg(),
    }


def block_preflight(label: str, log_path: Path | None = None):
    """Record machine state and enforce the requested 3% battery stop floor."""
    top = subprocess.run(
        ["top", "-l", "1", "-n", "20"], check=False, capture_output=True, text=True
    ).stdout
    battery = subprocess.run(
        ["pmset", "-g", "batt"], check=True, capture_output=True, text=True
    ).stdout
    power = subprocess.run(
        ["pmset", "-g", "custom"], check=True, capture_output=True, text=True
    ).stdout
    text = f"\n=== {label} ===\n{battery}\n{power}\n{top}\n"
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as stream:
            stream.write(text)
    import re

    match = re.search(r"(\d+)%", battery)
    if match is None:
        raise RuntimeError("Unable to determine battery percentage; refusing benchmark block")
    if int(match.group(1)) <= 3:
        raise RuntimeError(f"Battery floor reached ({match.group(1)}%); stopped before {label}")
    return text
