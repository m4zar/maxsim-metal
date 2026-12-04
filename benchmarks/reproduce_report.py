"""Resume-safe, local-only runner for the PRB-M4 three-arm measurement."""

from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import torch

# Published kernel lookup is public/read-only; never attach a cached Hub credential.
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

from report_harness import block_preflight, environment, load_arms
from report_grid import run_case
from report_scifact import load_embeddings, score_all

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
EMBEDDINGS = RESULTS / "scifact_embeddings.safetensors"
SCIFACT = RESULTS / "prb_m4_scifact.json"
TRAINING = RESULTS / "prb_m4_cached_training.json"
LOG = RESULTS / "machine.log"


def load_json(path: Path, initial: dict) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return initial


def checkpoint(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=1))
    temporary.replace(path)


def resolved_kernel_revision(arms) -> str:
    module_name = type(arms.metal_kernel.layers.MaxSim()).__module__
    module = sys.modules.get(module_name)
    source = str(getattr(module, "__file__", ""))
    match = re.search(r"/([0-9a-f]{40})/", source)
    return match.group(1) if match else source


def run() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    start = time.time()
    battery = subprocess.run(
        ["pmset", "-g", "batt"], check=True, capture_output=True, text=True
    ).stdout
    if "AC Power" not in battery:
        raise RuntimeError("Expected AC power; refusing to start PRB-M4 run")

    arms = load_arms()
    data = load_embeddings(EMBEDDINGS)
    env = environment()
    env["kernel_revision_resolved"] = resolved_kernel_revision(arms)

    scoring = load_json(
        SCIFACT,
        {"env": env, "runs": 7, "rounds": 3, "scoring": []},
    )
    done_scoring = {row["dtype"] for row in scoring["scoring"]}
    for dtype_name in ("fp32", "fp16", "bf16"):
        if dtype_name in done_scoring:
            continue
        rows = score_all(
            arms, data, runs=7, rounds=3, output_dir=RESULTS,
            dtype_names=[dtype_name],
        )
        scoring["scoring"].extend(rows)
        checkpoint(SCIFACT, scoring)
        print(f"Completed SciFact {dtype_name}", flush=True)

    training = load_json(
        TRAINING,
        {"env": env, "runs": 7, "rounds": 3, "case": "official_cached_contrastive", "rows": []},
    )
    done_training = {row["dtype"] for row in training["rows"]}
    for dtype_name, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        if dtype_name in done_training:
            continue
        block_preflight(f"cached contrastive forward+backward {dtype_name}", LOG)
        row = run_case(
            arms, 32, 256, 32, 220, 128, dtype,
            runs=7, rounds=3, training=True,
        )
        row["label"] = "official_cached_contrastive"
        training["rows"].append(row)
        checkpoint(TRAINING, training)
        print(f"Completed cached contrastive {dtype_name}", flush=True)
        gc.collect()
        torch.mps.empty_cache()

    for result_path, result in ((SCIFACT, scoring), (TRAINING, training)):
        result["env"]["load_average_after"] = os.getloadavg()
        checkpoint(result_path, result)
    print(
        json.dumps(
            {
                "scifact_dtypes": sorted(
                    row["dtype"] for row in scoring["scoring"]
                ),
                "cached_training_dtypes": sorted(
                    row["dtype"] for row in training["rows"]
                ),
                "kernel_revision_resolved": env["kernel_revision_resolved"],
                "wall_seconds": round(time.time() - start, 1),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()
