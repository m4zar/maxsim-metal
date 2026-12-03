"""Retrieval quality after training on SciFact, Sentence Transformers' own scoring against the kernel.

This script repeats the comparison behind the training quality table of the README. Training on
mps is not deterministic, so a rerun gives slightly different values. Run from a checkout that
includes the build directory:

    python benchmarks/training_quality.py

Requires torch, kernels and sentence-transformers. Three seeds of 290 steps on the SciFact
train pairs, once per scoring arm, with the same data order and dropout seeds. Both arms are
evaluated with Sentence Transformers' own scoring: the 300 test queries against 1,500
abstracts that include every relevant one. The script prints the mean difference between the
arms and the range of Sentence Transformers' own scoring across the seeds.
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import statistics
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import KernelConfig

MODEL = "answerdotai/answerai-colbert-small-v1"
SEEDS = (0, 1, 2)
EPOCHS = 5
BATCH = 16
LEARNING_RATE = 2e-5
EVAL_CORPUS = 1500
METRICS = ("Recall@10", "nDCG@10", "MRR@10")
LOSS = "Mean loss, last 50 steps"


def read_lines(name):
    path = hf_hub_download("mteb/scifact", name, repo_type="dataset")
    return Path(path).read_text().splitlines()


def load_scifact():
    corpus = [json.loads(line) for line in read_lines("corpus.jsonl")]
    documents = {d["_id"]: f"{d.get('title', '')} {d['text']}".strip() for d in corpus}
    queries = {q["_id"]: q["text"] for q in map(json.loads, read_lines("queries.jsonl"))}
    pairs = []
    for line in read_lines("qrels/train.tsv")[1:]:
        query_id, document_id, _ = line.split()
        if query_id in queries and document_id in documents:
            pairs.append((queries[query_id], documents[document_id]))
    relevant = {}
    for line in read_lines("qrels/test.tsv")[1:]:
        query_id, document_id, score = line.split()
        relevant.setdefault(query_id, {})[document_id] = int(score)
    corpus_ids = {d for judged in relevant.values() for d in judged}
    for document_id in documents:
        if len(corpus_ids) >= EVAL_CORPUS:
            break
        corpus_ids.add(document_id)
    return pairs, queries, documents, relevant, sorted(corpus_ids)


def features(model, texts, task):
    tokens = model.tokenize(texts)
    tokens = {name: value.to("mps") if torch.is_tensor(value) else value for name, value in tokens.items()}
    tokens["task"] = task
    return tokens


def train(model, pairs, seed):
    from sentence_transformers.multi_vector_encoder.losses import MultiVectorMultipleNegativesRankingLoss

    loss_function = MultiVectorMultipleNegativesRankingLoss(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    order = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(seed)).tolist()
    losses = []
    model.train()
    for epoch in range(EPOCHS):
        for start in range(0, len(order), BATCH):
            batch = [pairs[i] for i in order[start : start + BATCH]]
            query_features = features(model, [q for q, _ in batch], "query")
            document_features = features(model, [d for _, d in batch], "document")
            optimizer.zero_grad()
            loss = loss_function([query_features, document_features])
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        torch.manual_seed(seed + 1000 + epoch)
    return losses


def evaluate(model, scorer, queries, documents, relevant, corpus_ids):
    model.eval()
    with torch.no_grad():
        query_embeddings = model.encode_query([queries[q] for q in relevant], batch_size=64, show_progress_bar=False)
        document_embeddings = model.encode_document(
            [documents[d] for d in corpus_ids], batch_size=64, show_progress_bar=False
        )
        scores = scorer(query_embeddings, document_embeddings).float().cpu()
    recall, ndcg, mrr = [], [], []
    for row, judged in zip(scores, relevant.values()):
        top = [corpus_ids[i] for i in row.topk(10).indices.tolist()]
        hits = [rank for rank, d in enumerate(top) if judged.get(d, 0) > 0]
        gain = sum(judged.get(d, 0) / math.log2(rank + 2) for rank, d in enumerate(top))
        ideal = sum(s / math.log2(rank + 2) for rank, s in enumerate(sorted(judged.values(), reverse=True)[:10]))
        recall.append(len(hits) / len(judged))
        ndcg.append(gain / ideal if ideal else 0.0)
        mrr.append(1 / (hits[0] + 1) if hits else 0.0)
    return {name: statistics.mean(values) for name, values in zip(METRICS, (recall, ndcg, mrr))}


def main():
    from kernels import get_local_kernel
    from sentence_transformers import MultiVectorEncoder
    from sentence_transformers.multi_vector_encoder.scoring.colbert import _MaxSimScorer

    repo = Path(__file__).resolve().parents[1]
    config = KernelConfig(
        {"STMaxSim": {"mps": f"{repo}:MaxSim"}, "STMaxSimPairwise": {"mps": f"{repo}:MaxSimPairwise"}},
        use_local_kernel=True,
    )
    layers = get_local_kernel(repo).layers
    metal = importlib.import_module(f"{layers.__name__.rpartition('.')[0]}._metal")
    shader, calls = metal.maxsim, [0]

    def counted_shader(*args, **kwargs):
        calls[0] += 1
        return shader(*args, **kwargs)

    metal.maxsim = counted_shader

    pairs, queries, documents, relevant, corpus_ids = load_scifact()
    results = {}
    for seed in SEEDS:
        arms = ("pytorch", "kernel") if seed % 2 == 0 else ("kernel", "pytorch")
        for arm in arms:
            torch.manual_seed(seed)
            model = MultiVectorEncoder(MODEL, device="mps")
            # Only the scorer changes between the arms, the backbone stays the same.
            model._similarity = _MaxSimScorer(config if arm == "kernel" else None)
            before = calls[0]
            losses = train(model, pairs, seed)
            steps = len(losses)
            used = calls[0] - before
            if (used < steps) if arm == "kernel" else (used > 0):
                raise RuntimeError(f"the {arm} arm made {used} shader calls in {steps} steps")
            results[arm, seed] = evaluate(model, _MaxSimScorer(None), queries, documents, relevant, corpus_ids)
            results[arm, seed][LOSS] = statistics.mean(losses[-50:])
            values = ", ".join(f"{name} {value:.5f}" for name, value in results[arm, seed].items())
            print(f"seed {seed}, {arm}, {steps} steps: {values}", flush=True)
            del model
            gc.collect()
            torch.mps.empty_cache()
    for name in (*METRICS, LOSS):
        baseline = [results["pytorch", seed][name] for seed in SEEDS]
        delta = statistics.mean(results["kernel", seed][name] - results["pytorch", seed][name] for seed in SEEDS)
        spread = max(baseline) - min(baseline)
        print(f"{name}: mean difference, kernel minus pytorch {delta:+.4f}, pytorch range across seeds {spread:.4f}")


if __name__ == "__main__":
    main()
