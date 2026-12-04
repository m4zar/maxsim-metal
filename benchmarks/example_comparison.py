"""Time the documented Sentence Transformers example against its PyTorch scorer."""

from __future__ import annotations

import time

import torch
from sentence_transformers import MultiVectorEncoder
from sentence_transformers.multi_vector_encoder.scoring.colbert import _MaxSimScorer
from transformers import KernelConfig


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

    for name, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
        queries = [embedding.to(dtype) for embedding in query]
        docs = [embedding.to(dtype) for embedding in documents]
        scores = {}
        for arm, scorer in scorers.items():
            torch.mps.synchronize()
            start = time.perf_counter()
            scores[arm] = scorer(queries, docs)
            torch.mps.synchronize()
            elapsed = time.perf_counter() - start
            print(f"{name} {arm}: {elapsed:.6f} s")
        difference = (scores["pytorch"] - scores["metal"]).abs().max().item()
        print(f"{name} maximum score difference: {difference:.12g}")


if __name__ == "__main__":
    main()
