"""Full SciFact scoring, retrieval quality, and FP64-reference gradient comparison."""

# ruff: noqa: I001, RUF100

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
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
    retrieval_metrics,
    sync,
)

MODEL = "answerdotai/answerai-colbert-small-v1"


def save_embeddings(path, data):
    from safetensors.torch import save_file  # pyright: ignore[reportMissingImports]

    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {
        **{f"query_{index}": value for index, value in enumerate(data["queries"])},
        **{f"document_{index}": value for index, value in enumerate(data["documents"])},
    }
    try:
        save_file(tensors, str(path))
    except OSError as error:
        raise RuntimeError(f"Cannot write embedding cache {path}") from error
    metadata = {
        key: value for key, value in data.items() if key not in {"queries", "documents"}
    }
    path.with_suffix(".json").write_text(json.dumps(metadata))


def load_embeddings(path):
    from safetensors import SafetensorError  # pyright: ignore[reportMissingImports]
    from safetensors.torch import load_file  # pyright: ignore[reportMissingImports]

    try:
        data = json.loads(path.with_suffix(".json").read_text())
        tensors = load_file(str(path), device="cpu")
    except (OSError, ValueError, SafetensorError) as error:
        raise RuntimeError(f"Cannot read embedding cache {path}") from error
    data["queries"] = [tensors[f"query_{index}"] for index in range(len(data["qids"]))]
    data["documents"] = [
        tensors[f"document_{index}"] for index in range(len(data["doc_ids"]))
    ]
    return data


def encode_embeddings(path):
    from huggingface_hub import hf_hub_download  # pyright: ignore[reportMissingImports]
    from sentence_transformers import MultiVectorEncoder  # pyright: ignore[reportMissingImports]

    corpus_path = hf_hub_download("mteb/scifact", "corpus.jsonl", repo_type="dataset")
    queries_path = hf_hub_download("mteb/scifact", "queries.jsonl", repo_type="dataset")
    qrels_path = hf_hub_download("mteb/scifact", "qrels/test.tsv", repo_type="dataset")
    corpus = [json.loads(line) for line in Path(corpus_path).read_text().splitlines()]
    query_text = {row["_id"]: row["text"] for row in map(json.loads, Path(queries_path).read_text().splitlines())}
    qrels = {}
    for line in Path(qrels_path).read_text().splitlines()[1:]:
        qid, did, score = line.split()
        qrels.setdefault(qid, {})[did] = int(score)
    qids = sorted(qrels)
    doc_ids = [row["_id"] for row in corpus]
    docs = [f"{row.get('title', '')} {row['text']}".strip() for row in corpus]
    queries = [query_text[qid] for qid in qids]
    model = MultiVectorEncoder(
        MODEL, device="mps", model_kwargs={"dtype": torch.float32}
    )
    model.encode_query(queries[:8], show_progress_bar=False)
    model.encode_document(docs[:32], show_progress_bar=False)
    sync()
    start = time.perf_counter()
    query_embeddings = model.encode_query(queries, show_progress_bar=False)
    sync()
    query_seconds = time.perf_counter() - start
    start = time.perf_counter()
    document_embeddings = model.encode_document(docs, show_progress_bar=False)
    sync()
    document_seconds = time.perf_counter() - start
    data = {
        "model": MODEL,
        "encoding_dtype": "fp32",
        "doc_ids": doc_ids,
        "qids": qids,
        "qrels": qrels,
        "queries": [embedding.detach().float().cpu() for embedding in query_embeddings],
        "documents": [
            embedding.detach().float().cpu() for embedding in document_embeddings
        ],
        "encode_queries_s": query_seconds,
        "encode_documents_s": document_seconds,
        "document_tokens": sum(len(embedding) for embedding in document_embeddings),
    }
    save_embeddings(path, data)
    return data


def gradient_metrics(actual, truth):
    if torch.equal(actual, truth):
        return {"rel_l2": 0.0, "cosine": 1.0, "norm_ratio": 1.0}
    actual = actual.detach().double().flatten()
    truth = truth.detach().double().flatten()
    rel_l2 = float((actual - truth).norm() / truth.norm())
    cosine = float(torch.nn.functional.cosine_similarity(actual, truth, dim=0))
    norm_ratio = float(actual.norm() / truth.norm())
    return {
        "rel_l2": round(rel_l2, 12),
        "cosine": round(cosine, 12),
        "norm_ratio": round(norm_ratio, 12),
    }


def score_all(arms, data, runs, rounds, output_dir, dtype_names=None):
    rows = []
    selected = DTYPES.items() if dtype_names is None else (
        (name, DTYPES[name]) for name in dtype_names
    )
    for dtype_name, dtype in selected:
        block_preflight(f"SciFact scoring {dtype_name}", output_dir / "machine.log")
        queries = [embedding.to("mps", dtype) for embedding in data["queries"]]
        documents = [embedding.to("mps", dtype) for embedding in data["documents"]]
        with torch.no_grad():
            outputs = {
                name: arms.public[name](queries, documents).cpu()
                for name in arms.public
            }
        reference = outputs["main"]
        row = {"dtype": dtype_name, "arms": {}, "times_ms": {}, "peaks_mib": {}}
        for name, scores in outputs.items():
            row["arms"][name] = retrieval_metrics(
                scores, data["qids"], data["doc_ids"], data["qrels"], reference
            )
            row["arms"][name]["max_abs_score_diff_vs_main"] = float(
                (scores - reference).abs().max()
            )
            row["arms"][name]["scores_equal_main"] = bool(
                torch.equal(scores, reference)
            )
        from safetensors.torch import save_file  # pyright: ignore[reportMissingImports]

        try:
            save_file(
                outputs, str(output_dir / f"scifact_scores_{dtype_name}.safetensors")
            )
        except OSError as error:
            raise RuntimeError(
                f"Cannot write SciFact scores for {dtype_name}"
            ) from error
        functions = {
            name: (lambda fn=fn, q=queries, d=documents: _inference(fn, q, d))
            for name, fn in arms.public.items()
        }
        row["times_ms"] = interleaved(functions, runs)
        row["peaks_mib"] = {
            name: peak_mib(fn, rounds) for name, fn in functions.items()
        }
        rows.append(row)
        del outputs, reference, functions, queries, documents
        gc.collect()
        torch.mps.empty_cache()
    return rows


def _inference(fn, queries, documents):
    with torch.no_grad():
        fn(queries, documents)


def precision_check(arms, data, query_count=8, document_count=64):
    queries = data["queries"][:query_count]
    documents = data["documents"][:document_count]
    a, am = arms.b_module._pad_multi_vector_inputs(queries, None)
    b, bm = arms.b_module._pad_multi_vector_inputs(documents, None)
    weights = torch.randn(len(a), len(b), generator=torch.Generator().manual_seed(1))
    x64 = a.double().requires_grad_()
    y64 = b.double().requires_grad_()
    truth_scores = arms.main_module._maxsim_score_documents(x64, y64, am, bm)
    truth_ga, truth_gb = torch.autograd.grad(
        (truth_scores * weights.double()).sum(), (x64, y64)
    )
    result = {"shape_a": list(a.shape), "shape_b": list(b.shape), "dtypes": {}}
    for dtype_name, dtype in DTYPES.items():
        rows = {}
        for name, fn in arms.direct.items():
            x = a.to("mps", dtype).detach().requires_grad_()
            y = b.to("mps", dtype).detach().requires_grad_()
            scores = fn(x, y, am.to("mps"), bm.to("mps"))
            ga, gb = torch.autograd.grad(
                (scores.float() * weights.to("mps")).sum(), (x, y)
            )
            rows[name] = {
                "scores_max_abs_err": float(
                    (scores.detach().cpu().double() - truth_scores).abs().max()
                ),
                "query": gradient_metrics(ga.cpu(), truth_ga),
                "document": gradient_metrics(gb.cpu(), truth_gb),
            }
            del x, y, scores, ga, gb
        result["dtypes"][dtype_name] = rows
        gc.collect()
        torch.mps.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=Path("results/scifact_embeddings.safetensors"),
    )
    parser.add_argument("--out", type=Path, default=Path("results/scifact.json"))
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--reencode", action="store_true")
    args = parser.parse_args()
    block_preflight("SciFact setup", args.out.parent / "machine.log")
    data = (
        encode_embeddings(args.embeddings)
        if args.reencode or not args.embeddings.exists()
        else load_embeddings(args.embeddings)
    )
    arms = load_arms()
    result = {
        "env": environment(),
        "model": data["model"],
        "encoding_dtype": data["encoding_dtype"],
        "encode_queries_s": data["encode_queries_s"],
        "encode_documents_s": data["encode_documents_s"],
        "queries": len(data["queries"]),
        "documents": len(data["documents"]),
        "document_tokens": data["document_tokens"],
        "runs": args.runs,
        "rounds": args.rounds,
        "scoring": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for row in score_all(arms, data, args.runs, args.rounds, args.out.parent):
        result["scoring"].append(row)
        args.out.write_text(json.dumps(result, indent=1))
        print(
            json.dumps({"done_scoring": row["dtype"], "times_ms": row["times_ms"]}),
            flush=True,
        )
    result["precision"] = precision_check(arms, data)
    result["env"]["load_average_after"] = os.getloadavg()
    args.out.write_text(json.dumps(result, indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
