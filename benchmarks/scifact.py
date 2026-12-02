"""SciFact scoring with Sentence Transformers, PyTorch against the kernel.

The performance table of the README comes from this script. Run from a checkout that
includes the build directory:

    python benchmarks/scifact.py

Requires torch, kernels and sentence-transformers. One process, interleaved, rotating
arm order, medians of 31 runs, peak memory above the live inputs.
"""

from __future__ import annotations

import gc
import json
import statistics
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import KernelConfig

MODEL = "answerdotai/answerai-colbert-small-v1"
RUNS = 31
WARMUP = 2
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def load_scifact():
    corpus_path = hf_hub_download("mteb/scifact", "corpus.jsonl", repo_type="dataset")
    queries_path = hf_hub_download("mteb/scifact", "queries.jsonl", repo_type="dataset")
    qrels_path = hf_hub_download("mteb/scifact", "qrels/test.tsv", repo_type="dataset")
    corpus = [json.loads(line) for line in Path(corpus_path).read_text().splitlines()]
    queries = {q["_id"]: q["text"] for q in map(json.loads, Path(queries_path).read_text().splitlines())}
    qids = sorted({line.split()[0] for line in Path(qrels_path).read_text().splitlines()[1:]})
    docs = [f"{d.get('title', '')} {d['text']}".strip() for d in corpus]
    return [queries[q] for q in qids], docs


def peak_mib(function, rounds=3):
    peaks = []
    for _ in range(rounds):
        gc.collect()
        torch.mps.synchronize()
        torch.mps.empty_cache()
        base = torch.mps.current_allocated_memory()
        torch.accelerator.reset_peak_memory_stats()
        function()
        torch.mps.synchronize()
        peaks.append((max(torch.accelerator.max_memory_allocated(), base) - base) / 2**20)
    return statistics.median(peaks)


def main():
    from sentence_transformers import MultiVectorEncoder

    repo = Path(__file__).resolve().parents[1]
    queries, documents = load_scifact()
    print(f"SciFact: {len(queries)} test queries against all {len(documents)} abstracts with {MODEL}")

    plain = MultiVectorEncoder(MODEL, device="mps", model_kwargs={"dtype": torch.float32})
    config = KernelConfig(
        {
            "STMaxSim": {"mps": f"{repo}:MaxSim"},
            "STMaxSimPairwise": {"mps": f"{repo}:MaxSimPairwise"},
        },
        use_local_kernel=True,
    )
    kernelized = MultiVectorEncoder(MODEL, device="mps", model_kwargs={"dtype": torch.float32}, kernel_config=config)

    print("encoding")
    start = time.perf_counter()
    query_embeddings = plain.encode_query(queries, show_progress_bar=False)
    document_embeddings = plain.encode_document(documents, show_progress_bar=False)
    torch.mps.synchronize()
    print(f"encoded in {time.perf_counter() - start:.0f} s")

    for name, dtype in DTYPES.items():
        query_list = [embedding.to("mps", dtype) for embedding in query_embeddings]
        document_list = [embedding.to("mps", dtype) for embedding in document_embeddings]
        arms = {
            "pytorch": (lambda q=query_list, d=document_list: plain.similarity(q, d)),
            "kernel": (lambda q=query_list, d=document_list: kernelized.similarity(q, d)),
        }
        with torch.no_grad():
            for _ in range(WARMUP):
                for function in arms.values():
                    function()
            times = {arm: [] for arm in arms}
            for repetition in range(RUNS):
                order = tuple(arms) if repetition % 2 == 0 else tuple(reversed(arms))
                for arm in order:
                    torch.mps.synchronize()
                    start = time.perf_counter()
                    arms[arm]()
                    torch.mps.synchronize()
                    times[arm].append((time.perf_counter() - start) * 1000)
            peaks = {arm: peak_mib(arms[arm]) for arm in arms}
        print(
            f"| `{name}` | {statistics.median(times['pytorch']) / 1000:.2f} s "
            f"| {statistics.median(times['kernel']) / 1000:.2f} s "
            f"| {peaks['pytorch']:.0f} MiB | {peaks['kernel']:.0f} MiB |"
        )
        del query_list, document_list
        gc.collect()
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
