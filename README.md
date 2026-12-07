# MaxSim Metal

Fused MaxSim scoring for Apple GPUs, distributed as a [Hugging Face kernel](https://huggingface.co/kernels/m4zar/maxsim-metal). It provides inference and training layers for late-interaction models such as ColBERT. The fused MaxSim algorithm comes from [Late Interaction Kernels (LIK) v0.4.5](https://github.com/hcompai/late-interaction-kernels/tree/b3b8fff7c143c1f90368bb9ae14c9b7820d157e3) by Aurélien Lac and Tony Wu at H Company. The Metal shaders here are a separate implementation of that algorithm.

The Sentence Transformers integration and optimization work are tracked in [pull request 4432](https://github.com/huggingface/sentence-transformers/pull/4432) and [pull request 4523](https://github.com/huggingface/sentence-transformers/pull/4523). The examples here keep using the existing Hub release at version `0`. The packaged integration is for Sentence Transformers; PyLate and other frameworks score token tensors through the direct interface below.

## Sentence Transformers

Install Sentence Transformers with kernel support:

```bash
pip install "sentence-transformers[kernels]>=6.3.0"
```

Select the MPS layers explicitly:

```python
from sentence_transformers import MultiVectorEncoder
from transformers import KernelConfig

model = MultiVectorEncoder(
    "lightonai/mLateOn",
    device="mps",
    kernel_config=KernelConfig(
        {
            "STMaxSim": {
                "mps": ("m4zar/maxsim-metal:MaxSim", {"version": 0, "trust_remote_code": True})
            },
            "STMaxSimPairwise": {
                "mps": ("m4zar/maxsim-metal:MaxSimPairwise", {"version": 0, "trust_remote_code": True})
            },
        },
    ),
)
queries = model.encode_query(["What is the capital of France?"])
documents = model.encode_document(["Paris is the capital of France.", "Berlin is the capital of Germany."])
scores = model.similarity(queries, documents)
```

Use this mapping on MPS only. A mapping that lists only `mps` leaves no CUDA scorer, so on a CUDA machine Sentence Transformers disables its default MaxSim kernel and falls back to its PyTorch scorer. `trust_remote_code=True` is required because the publisher is not trusted by default.

## Direct kernel use

Install the loader and PyTorch with MPS, then load the kernel directly:

```bash
pip install kernels
```

```python
import torch
import torch.nn.functional as F
from kernels import get_kernel

kernel = get_kernel("m4zar/maxsim-metal", version=0, trust_remote_code=True)

queries = F.normalize(torch.randn(2, 32, 128, device="mps"), dim=-1).half().requires_grad_()
documents = F.normalize(torch.randn(4, 180, 128, device="mps"), dim=-1).half().requires_grad_()
query_mask = torch.ones(2, 32, dtype=torch.bool, device="mps")
document_mask = torch.ones(4, 180, dtype=torch.bool, device="mps")
document_mask[:, 150:] = False

scores = kernel.layers.MaxSim()(queries, documents, query_mask, document_mask)
paired_scores = kernel.layers.MaxSimPairwise()(queries, documents[:2], query_mask, document_mask[:2])
scores.sum().backward()
```

## Benchmarks

The following results were measured on an Apple M5 Max with MPS. Each table uses its report's protocol and should only be compared within that table.

### Documented usage example

Method: score the documented query and two document texts, warming up with 3 calls then timing medians of 31 calls per dtype. The example is launch-bound, so steady-state times are sub-millisecond for both scorers. The first Metal call compiles the shader and runs the layout probe, and is reported separately rather than included in the table. Source: `benchmarks/example_comparison.py`, Apple M5 Max, macOS 27.2.1, PyTorch 2.15.0, `kernels` 0.17.3, MPS, AC power. Results: `benchmarks/results/example_comparison.json`.

Environment: Apple M5 Max, macOS 27.2.1, Python 3.12.13, PyTorch 2.15.0, `kernels` 0.17.3, Sentence Transformers 6.4.0.dev0, Transformers 5.22.2, AC power (High Power mode). Result file: `benchmarks/results/example_comparison.json`. Run from the repository root on an MPS Mac, in the environment set up under [Reproduction commands](#reproduction-commands):

```bash
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "$WORK/py/bin/python" benchmarks/example_comparison.py
```

| Dtype | PyTorch reference | Metal | Maximum score difference |
| --- | ---: | ---: | ---: |
| FP32 | 0.52 ms | 0.48 ms | 0.000208 |
| FP16 | 0.53 ms | 0.46 ms | 0.000654 |
| BF16 | 0.37 ms | 0.31 ms | 0.00614 |

First-call shader compile (cold): ~0.5 s, measured separately and not included above.

### Training memory

FP32 forward and backward through Sentence Transformers' `_MaxSimScorer`, using padded masks and allocator peak above live inputs. Values are medians of three rounds. Shapes use `Lq=32`, `Ld=512` or `180`, and `dim=128`. Source: `benchmarks/report_memory.py`, Apple M5 Max, macOS 27.2.1, PyTorch 2.15.0, `kernels` 0.17.3. Results: `benchmarks/results/memory.json`.

Environment: Apple M5 Max, macOS 27.2.1, Python 3.12.13, PyTorch 2.15.0, `kernels` 0.17.3, Sentence Transformers 6.4.0.dev0, Transformers 5.22.2, AC power (High Power mode). Result file: `benchmarks/results/memory.json`. Run from the repository root on an MPS Mac, in the environment set up under [Reproduction commands](#reproduction-commands): `$WORK/st` is Sentence Transformers at `0ca75d3`, `$WORK/st-pr4523` is PR #4523 at `b787b40`.

```bash
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "$WORK/py/bin/python" benchmarks/report_memory.py --arm main --st-source "$WORK/st" --out "$WORK/memory-main.json"
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "$WORK/py/bin/python" benchmarks/report_memory.py --arm pr4523 --st-source "$WORK/st-pr4523" --out "$WORK/memory-pr4523.json"
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "$WORK/py/bin/python" benchmarks/report_memory.py --arm kernel --out "$WORK/memory-kernel.json"
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "$WORK/py/bin/python" benchmarks/report_memory.py --consolidate --in-dir "$WORK" --out benchmarks/results/memory.json
```

| Shape | PyTorch main | PyTorch PR #4523 | Metal kernel |
| --- | ---: | ---: | ---: |
| 16 × 5,000 × 512 | 2,580.0 MiB | 2,580.0 MiB | 2,571.1 MiB |
| 16 × 1,000 × 180 | 1,248.1 MiB | 629.3 MiB | 176.0 MiB |

Reproduce its two shapes and three arms with `benchmarks/report_memory.py` as shown below.

### SciFact scoring and cached-contrastive training

SciFact scoring compares 300 test queries with 5,183 abstracts. Cached-contrastive training uses `Q32 × N256 × S32 × T220 × H128`. Times are medians of seven timed repetitions after one warm-up, with rotating arm order. The PR arm is identified by commit `8870eb1c`, which is a commit identifier rather than a PR number. Source: `benchmarks/reproduce_report.py`, Apple M5 Max, macOS 27.2.1, PyTorch 2.15.0, `kernels` 0.17.3, Sentence Transformers 6.4.0.dev0, Transformers 5.22.2, MPS. Results: `benchmarks/results/scifact_scoring.json` and `benchmarks/results/cached_training.json`.

Environment: Apple M5 Max, macOS 27.2.1, Python 3.12.13, PyTorch 2.15.0, `kernels` 0.17.3, Sentence Transformers 6.4.0.dev0, Transformers 5.22.2, power mode not recorded. Result file: `benchmarks/results/scifact_scoring.json`, `benchmarks/results/cached_training.json`. Run from the repository root on an MPS Mac, in the environment set up under [Reproduction commands](#reproduction-commands): `$WORK/st-prb` is PR B at `8870eb1c`. These two result files do not record the command used at measurement time; the command below is the reproduction recipe.

```bash
MAXSIM_MAIN_SOURCE="$WORK/st" MAXSIM_B_SOURCE="$WORK/st-prb" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "$WORK/py/bin/python" benchmarks/reproduce_report.py
```

| Workload | Dtype | Sentence Transformers main | PR B (`8870eb1c`) | Metal kernel |
| --- | --- | ---: | ---: | ---: |
| SciFact scoring | FP32 | 1,789.775 ms | 478.434 ms | 126.368 ms |
| SciFact scoring | FP16 | 1,908.145 ms | 315.838 ms | 149.411 ms |
| SciFact scoring | BF16 | 2,267.410 ms | 345.158 ms | 177.163 ms |
| Cached-contrastive forward and backward | FP16 | 14.837 ms | 3.889 ms | 1.551 ms |
| Cached-contrastive forward and backward | BF16 | 58.309 ms | 12.564 ms | 5.850 ms |

The measured scores are not bit-identical: the largest reported SciFact score difference was 0.034134, with 97.13% top-ten overlap. Training score differences do not establish gradient equality.

### Reproduction commands

Run on an MPS Mac with AC power. The first command block checks out the Sentence Transformers source used for the comparison, installs the runtime, and reproduces the documented-usage and memory tables. The second block fetches the PR B commit and reproduces the SciFact and cached-training tables. Results vary with hardware and runtime load.

```bash
WORK=$(mktemp -d)
git clone https://github.com/huggingface/sentence-transformers.git "$WORK/st"
git -C "$WORK/st" checkout 0ca75d3020649caa9ac4d46490141f2d74a8d33d
git -C "$WORK/st" worktree add "$WORK/st-pr4523" b787b402f2883bad52e99573b82e757c3887492c
python3 -m venv "$WORK/py"
"$WORK/py/bin/python" -m pip install \
  "torch==2.15.0" "kernels==0.17.3" "transformers==5.22.2" \
  "sentence-transformers @ git+https://github.com/huggingface/sentence-transformers.git@0ca75d3020649caa9ac4d46490141f2d74a8d33d" \
  safetensors
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "$WORK/py/bin/python" benchmarks/report_memory.py \
  --arm main --st-source "$WORK/st" --out "$WORK/memory-main.json"
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "$WORK/py/bin/python" benchmarks/report_memory.py \
  --arm pr4523 --st-source "$WORK/st-pr4523" --out "$WORK/memory-pr4523.json"
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "$WORK/py/bin/python" benchmarks/report_memory.py \
  --arm kernel --out "$WORK/memory-kernel.json"
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "$WORK/py/bin/python" benchmarks/report_memory.py \
  --consolidate --in-dir "$WORK" --out benchmarks/results/memory.json
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "$WORK/py/bin/python" benchmarks/example_comparison.py
```

```bash
git -C "$WORK/st" fetch origin 8870eb1c
git -C "$WORK/st" worktree add "$WORK/st-prb" FETCH_HEAD
MAXSIM_MAIN_SOURCE="$WORK/st" MAXSIM_B_SOURCE="$WORK/st-prb" \
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "$WORK/py/bin/python" benchmarks/reproduce_report.py
```

The SciFact runner writes `benchmarks/results/scifact_scoring.json` and `benchmarks/results/cached_training.json` directly, resume-safe: it skips dtypes already recorded, so remove those two files to re-measure from scratch. The embeddings, per-dtype score tensors and machine snapshots it writes alongside them stay git-ignored. The synthetic scripts in `benchmarks/benchmark.py`, `benchmarks/scifact.py`, and `benchmarks/training.py` remain separate workloads.

## Limitations

- Metal and MPS only. Requires macOS 26 or newer and PyTorch 2.11 or newer.
- Tested on an Apple M5 Max (macOS 27.2.1) with PyTorch 2.15.0 and `kernels` 0.17.3; all 119 tests pass. The release workflow also runs the suite under `kernels` 0.18.3 and 0.19.1. Other Apple GPUs and runtime combinations have not been verified.
- FP16, BF16, and FP32 inputs are supported. The accelerated path uses half precision with FP32 accumulation, so scores and gradients can differ from full-precision PyTorch. Near-tied document tokens can change the selected gradient path.
- The Metal-only build is not a CPU kernel. The CPU loader rejects it. Sentence Transformers falls back to its PyTorch scorer on CPU.
- Double backward is not supported.

## Development

Build the kernel with the pinned kernel-builder (Nix with flakes and the Metal toolchain, `xcodebuild -downloadComponent MetalToolchain`). The bundle is written to `build/`, which is git-ignored:

```bash
nix run -L github:huggingface/kernels/32b3dc8cea813b011885fa656121fe8d9c8415ea#kernel-builder -- check-config .
nix run -L github:huggingface/kernels/32b3dc8cea813b011885fa656121fe8d9c8415ea#kernel-builder -- build .
```

Run the test suite on an MPS Mac. The tests load the local `build/` with `kernels.get_local_kernel`:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install "torch==2.15.0" "kernels==0.17.3" "transformers==5.22.2" \
  "sentence-transformers @ git+https://github.com/huggingface/sentence-transformers.git@0ca75d3020649caa9ac4d46490141f2d74a8d33d" \
  pytest
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 .venv/bin/python -m pytest tests -q
```

On the Apple M5 Max above this gives 119 passed. Benchmark runners write their results to `benchmarks/results/` (see [its index](benchmarks/results/README.md)); releases follow [RELEASING.md](RELEASING.md).

## Citation

Please credit the original kernel authors using the [upstream citation](https://github.com/hcompai/late-interaction-kernels#citation):

```bibtex
@software{late_interaction_kernels_2026,
  author  = {Lac, Aurélien and Wu, Tony},
  title   = {{late-interaction-kernels}: Fused Triton kernels for late-interaction scoring},
  year    = {2026},
  url     = {https://github.com/hcompai/late-interaction-kernels},
}
```

To refer to this Metal port specifically:

```bibtex
@software{bona2026maxsimmetal,
  author  = {Bona, Lorenzo},
  title   = {{MaxSim Metal}: a Metal port of the Late Interaction Kernels MaxSim for Apple silicon},
  year    = {2026},
  version = {0},
  url     = {https://github.com/m4zar/maxsim-metal}
}
```

## Reporting problems

Open an issue in this repository and include your Apple chip, macOS and PyTorch versions, the input shapes and dtypes, and a minimal reproducer.

## License

Apache License 2.0. See [LICENSE](LICENSE). LIK and Sentence Transformers use the same license.
