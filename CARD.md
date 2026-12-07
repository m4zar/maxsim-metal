---
library_name: kernels
license: apache-2.0
tags:
  - kernels
  - metal
  - maxsim
  - colbert
  - late-interaction
  - sentence-transformers
---

# MaxSim Metal

Fused Metal MaxSim scoring for Apple GPUs, packaged for [Hugging Face Kernels](https://huggingface.co/docs/kernels) and intended for [Sentence Transformers](https://sbert.net) on `mps`. It scores token embeddings from late interaction models such as [ColBERT](https://arxiv.org/abs/2004.12832), with inference and training support.

The fused MaxSim algorithm comes from [Late Interaction Kernels (LIK) v0.4.5](https://github.com/hcompai/late-interaction-kernels/tree/b3b8fff7c143c1f90368bb9ae14c9b7820d157e3) by Aurélien Lac and Tony Wu at H Company. The Metal shaders here are a separate implementation that follows the [late-interaction-kernels](https://huggingface.co/kernels/sentence-transformers/late-interaction-kernels/tree/bdd235fe855f76464b278e2d088443b2b6249648) layers used by Sentence Transformers on CUDA. This package uses the Apache 2.0 license, as do LIK and Sentence Transformers.

## What does it compute?

For each query token, MaxSim finds the document token with the highest dot product, then sums those maxima over the query:

$$
\operatorname{MaxSim}(Q, D) = \sum_{i \in \text{valid query tokens}} \max_{j \in \text{valid document tokens}} Q_i^\top D_j
$$

One simdgroup scores each query and document pair with Metal 4 tensor ops, on Apple GPUs running macOS 26. The `[Nq, Nd, Lq, Ld]` similarity tensor is never written to memory. This reduces intermediate memory use and can accelerate scoring, especially for larger batches or longer documents. Both layers support autograd. The backward also runs in a single Metal shader. It gathers the winning rows through the argmax and accumulates both gradients in `float32`.

## Quickstart

Use a Mac with Apple Silicon, macOS 26 or newer, and PyTorch 2.11 or newer with the `mps` backend. No Xcode or Metal toolchain is needed. The shader compiles on the first call with `torch.mps.compile_shader`. With PyTorch 2.10 or older, scoring falls back to PyTorch.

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

print(scores.shape)  # torch.Size([2, 4])
print(paired_scores.shape)  # torch.Size([2])
scores.sum().backward()
```

`trust_remote_code=True` allows the loader to execute Python code from this kernel repository. The first call in a process compiles the shader and runs the layout probe.

Tested on an M5 Max (macOS 27.2.1) with PyTorch 2.15 and `kernels` 0.18.3 and 0.19.1. All 119 tests pass with both versions of `kernels`.

## Sentence Transformers

Sentence Transformers 6.3.0 or newer does not select this kernel by default. Enable it with a `kernel_config`:

```bash
pip install "sentence-transformers[kernels]>=6.3.0"
```

```python
from sentence_transformers import MultiVectorEncoder
from transformers import KernelConfig

model = MultiVectorEncoder(
    "lightonai/mLateOn",
    device="mps",
    kernel_config=KernelConfig(
        {
            "STMaxSim": {"mps": ("m4zar/maxsim-metal:MaxSim", {"version": 0, "trust_remote_code": True})},
            "STMaxSimPairwise": {"mps": ("m4zar/maxsim-metal:MaxSimPairwise", {"version": 0, "trust_remote_code": True})},
        },
    ),
)
queries = model.encode_query(["What is the capital of France?"])
documents = model.encode_document(["Paris is the capital of France.", "Berlin is the capital of Germany."])
scores = model.similarity(queries, documents)
```

`trust_remote_code=True` is required because `m4zar` is not a trusted publisher, and `version` because Sentence Transformers asks for version 1 by default. On CUDA this mapping disables the default MaxSim kernel, so use it only on a Mac.

## Scoring interface

| Layer | Query shape | Document shape | Output shape |
| --- | --- | --- | --- |
| `MaxSim` | `[Nq, Lq, dim]` | `[Nd, Ld, dim]` | `[Nq, Nd]` |
| `MaxSimPairwise` | `[B, Lq, dim]` | `[B, Ld, dim]` | `[B]` |

`MaxSim` scores every query against every document, for example for in-batch training. `MaxSimPairwise` scores corresponding pairs, for example for reranking, without computing the full cross product.

- Inputs must share the embedding dimension, device, and dtype.
- Masks have shape `[batch_size, sequence_length]`, with `True` for valid tokens and `False` for padding, on the same device as the embeddings. Pass `None` for either mask to include all tokens.
- Query masks exclude tokens from the sum. Document masks exclude tokens from the maximum. Documents with no valid tokens receive a score of `-1e9`, and a zero-width document returns `NaN` with a non-finite query, as PyTorch does.
- The layers use dot products and do not normalize embeddings internally.
- Scores are returned in `torch.float32`.

## Precision and compatibility

Supports `float16`, `bfloat16`, and `float32` inputs. The accelerated path uses half precision with `float32` accumulation, so scores and gradients may differ slightly from full-precision PyTorch. Values outside ±65504 overflow when computed in `float16`.

`float32` and `bfloat16` inputs are converted to `float16` internally, and gradients are returned in the input dtype, gathered from the original inputs rather than the converted copies, so a dtype the backward cannot read raises instead of scoring. On SciFact with `float32` inputs, scores differ from PyTorch's by at most 4.3e-3. Where document tokens are nearly tied, a training gradient can flow to a different token than in PyTorch. A NaN in a masked or losing document token does not reach the gradients, where the dense reference formulation evaluates 0 * NaN and returns NaN.

Scoring falls back to PyTorch for other dtypes or devices, empty inputs, non-boolean query masks, execution inside `torch.compile`, unsupported macOS, PyTorch, GPU layouts or shader compilation, and a backward pass with document gradients under `torch.use_deterministic_algorithms(True)`. Inside Sentence Transformers the fallback is its own scoring function, so scores and gradients match scoring without the kernel. Double backward (`create_graph=True`) is not supported.

## Performance

The table measures scoring the 300 SciFact test queries against all 5,183 abstracts with `answerdotai/answerai-colbert-small-v1` through `MultiVectorEncoder.similarity`, on an M5 Max with macOS 27.2.1 and PyTorch 2.15. Times are medians of 31 interleaved runs in High Power mode, and peaks are memory above the inputs. The PyTorch column uses Sentence Transformers' own scoring on main, without the pending MaxSim `bmm` change. Results: `benchmarks/results/card_performance.json`.

Environment: Apple M5 Max, macOS 27.2.1, PyTorch 2.15.0, AC power (High Power mode), kernel build `2997d12` (published Hub revision `e9d2e9f`, `version=0`). The kernel was loaded from the Hub through Sentence Transformers' `kernel_config`. The `kernels` loader version was not recorded for this run. Result file: `benchmarks/results/card_performance.json`.

```bash
pip install torch kernels sentence-transformers
python benchmarks/scifact.py
```

| Input dtype | Scoring, PyTorch | Scoring, this kernel | Peak, PyTorch | Peak, this kernel |
| --- | --- | --- | --- | --- |
| `float32` | 2.16 s | 0.15 s | 394 MiB | 21 MiB |
| `float16` | 1.94 s | 0.14 s | 202 MiB | 15 MiB |
| `bfloat16` | 2.23 s | 0.17 s | 202 MiB | 15 MiB |

The forward keeps the algorithm of the previously published kernel. SciFact scoring times are 0.99 to 1.04x those of the previous build.

### Training

Forward and backward on the Sentence Transformers contrastive shapes, with dimension 128 and `float32` inputs. The reference is `layers._reference`, and peak memory is measured above the inputs. Results: `benchmarks/results/card_training.json`.

Environment: Apple M5 Max, macOS 27.2.1, PyTorch 2.15.0, AC power (High Power mode), kernel build `2997d12` (published Hub revision `e9d2e9f`, `version=0`). The kernel was loaded from this checkout with `kernels.get_local_kernel`. The `kernels` loader version was not recorded for this run. Result file: `benchmarks/results/card_training.json`.

```bash
pip install torch kernels
python benchmarks/training.py
```

| Queries x documents | PyTorch reference | Metal | Peak, PyTorch | Peak, Metal |
| --- | --- | --- | --- | --- |
| 32 x 32 | 1.56 ms | 0.39 ms | 48.0 MiB | 3.6 MiB |
| 32 x 256 | 15.1 ms | 1.35 ms | 440.1 MiB | 29.1 MiB |

I also ran the official `training_contrastive.py` script with ModernBERT-base + Dense 128, batch size 32, fp32 weights and bf16 autocast. Over 50 steps and 5 interleaved runs, the full training step showed no measurable difference from Sentence Transformers' own scoring.

### Training quality

I compared the kernel with Sentence Transformers' own scoring on SciFact using `answerdotai/answerai-colbert-small-v1`. I ran the experiment three times, with three seeds and 290 training steps per seed.

Both models are evaluated using Sentence Transformers' own scoring on the 300 test queries against 1,500 abstracts, including all relevant abstracts.

Environment: Apple M5 Max, macOS 27.2.1, PyTorch 2.15.0, AC power (High Power mode), kernel build `2997d12` (published Hub revision `e9d2e9f`, `version=0`). The kernel was loaded from this checkout with `kernels.get_local_kernel`. The `kernels` loader version was not recorded for this run. Result file: `benchmarks/results/card_training_quality.json`.

```bash
pip install torch kernels sentence-transformers
python benchmarks/training_quality.py
```

| Metric | Mean difference, run 1 | Mean difference, run 2 | Mean difference, run 3 | Variation between seeds, run 1 |
| --- | ---: | ---: | ---: | ---: |
| Recall@10 | +0.0000 | +0.0011 | +0.0000 | 0.018 |
| nDCG@10 | +0.0002 | +0.0015 | -0.0006 | 0.0135 |
| MRR@10 | +0.0002 | +0.0017 | -0.0009 | 0.0161 |
| Mean loss, last 50 steps | +0.0001 | +0.0000 | +0.0001 | 0.0111 |

Differences are Metal minus PyTorch. In all three runs, the differences between implementations are smaller than the variation between seeds.

Training on `mps` is not deterministic. Run `python benchmarks/training_quality.py` to reproduce the comparison. Results: `benchmarks/results/card_training_quality.json`.

## Support and contributions

Feedback, contributions and discussions about the kernel design and implementation are welcome. For questions or issues, use the [Hub discussions](https://huggingface.co/kernels/m4zar/maxsim-metal/discussions). I'm happy to help with usage, check other configurations and discuss possible improvements.

When reporting an issue, include your chip, macOS and PyTorch versions, input shapes and dtypes, and a minimal reproducer.

## Benchmarks

The `benchmarks/` folder contains the benchmark scripts. Run them from a checkout with the build directory.

- `python benchmarks/scifact.py` compares scoring against Sentence Transformers' own implementation. Requires `sentence-transformers`.
- `python benchmarks/training.py` measures forward, backward and memory against `layers._reference`.
- `python benchmarks/training_quality.py` repeats the training quality comparison with its three seeds. Requires `sentence-transformers`. Training on `mps` is not deterministic, so a rerun gives slightly different values.
- `kernels benchmark .` measures the synthetic shapes in `benchmarks/benchmark.py`. Requires `pip install "kernels[benchmark]"`.

## Citation

Please credit the original kernel authors using the [upstream citation](https://github.com/hcompai/late-interaction-kernels#citation):

{% raw -%}
```bibtex
@software{late_interaction_kernels_2026,
  author  = {Lac, Aurélien and Wu, Tony},
  title   = {{late-interaction-kernels}: Fused Triton kernels for late-interaction scoring},
  year    = {2026},
  url     = {https://github.com/hcompai/late-interaction-kernels},
}
```
{% endraw -%}
