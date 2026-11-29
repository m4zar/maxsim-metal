---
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

On Apple Silicon, `use_kernels=True` in Sentence Transformers scores with plain PyTorch on `mps`. This package provides a fused Metal MaxSim kernel that you can enable there through `kernel_config`, with inference and training support.

It scores token embeddings from late interaction models such as [ColBERT](https://arxiv.org/abs/2004.12832), is packaged for [Hugging Face Kernels](https://huggingface.co/docs/kernels), and is intended for use with [Sentence Transformers](https://sbert.net).

## Credits

The fused MaxSim algorithm comes from [Late Interaction Kernels (LIK)](https://github.com/hcompai/late-interaction-kernels) by Aurélien Lac and Tony Wu at H Company. It takes the maximum over document tokens during scoring instead of materializing the full token similarity tensor.

The `MaxSim` and `MaxSimPairwise` interfaces and PyTorch reference behavior follow the [late-interaction-kernels](https://huggingface.co/kernels/sentence-transformers/late-interaction-kernels) package used by Sentence Transformers on CUDA, which builds on LIK.

The Metal shaders here are a separate implementation. They do not reuse LIK's Triton kernels or port its existing Metal code. I've also proposed a Metal 4 path upstream in [hcompai/late-interaction-kernels#116](https://github.com/hcompai/late-interaction-kernels/pull/116).

This package uses the Apache 2.0 license, as do LIK and the Sentence Transformers package.

## What does it compute?

For each query token, MaxSim finds the document token with the highest dot product, then sums those maxima over the query:

$$
\operatorname{MaxSim}(Q, D) = \sum_{i \in \text{valid query tokens}} \max_{j \in \text{valid document tokens}} Q_i^\top D_j
$$

One simdgroup scores each query and document pair with Metal 4 tensor ops, on Apple GPUs running macOS 26. The `[Nq, Nd, Lq, Ld]` similarity tensor is never written to memory. Both layers support autograd.

## Requirements

- An Apple Silicon Mac, macOS 26 or newer, and PyTorch 2.11 or newer with the `mps` backend.
- No Xcode or Metal toolchain is needed. The shader compiles at runtime with `torch.mps.compile_shader`.

The kernel probes the GPU's cooperative tensor layout on first use. If the layout or shader compilation is unsupported, scoring falls back to PyTorch. Older macOS and PyTorch versions also use the PyTorch path. See [Precision, gradients and fallbacks](#precision-gradients-and-fallbacks).

Tested on an M5 Max (macOS 27.2.1) with PyTorch 2.15 and 2.11, and on an M2 (macOS 26.6.1) with PyTorch 2.15. PyTorch 2.10 and 2.6 use the PyTorch scoring path.

## Quickstart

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

`trust_remote_code=True` allows the loader to execute Python code from this kernel repository. The first call also compiles the shader and runs the layout probe.

## Sentence Transformers

Sentence Transformers does not select this kernel by default. Opt in with a `kernel_config` that maps `STMaxSim` (all-pairs scoring) and `STMaxSimPairwise` (aligned pairs) to this repository. `trust_remote_code=True` is required because the repository is not from a trusted kernel publisher.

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

`version=0` is needed because Sentence Transformers asks for version 1 when neither `version` nor `revision` is given, and this repository only has version 0. The mapping also applies to training losses that use the model's similarity function. Pin `revision` instead of `version` to freeze the code that runs on your Mac.

## Scoring interface

| Layer | Query shape | Document shape | Output shape |
| --- | --- | --- | --- |
| `MaxSim` | `[Nq, Lq, dim]` | `[Nd, Ld, dim]` | `[Nq, Nd]` |
| `MaxSimPairwise` | `[B, Lq, dim]` | `[B, Ld, dim]` | `[B]` |

- Inputs must share the embedding dimension, device, and dtype.
- Masks have shape `[batch_size, sequence_length]`, with `True` for valid tokens and `False` for padding. Pass `None` for either mask to include all tokens.
- Query masks exclude tokens from the sum. Document masks exclude tokens from the maximum. Documents with no valid tokens receive a score of `-1e9`.
- The layers use dot products and do not normalize embeddings internally.
- Scores are returned in `torch.float32`.

## Precision, gradients and fallbacks

Supports `float16`, `bfloat16`, and `float32` inputs. The accelerated path uses half precision with `float32` accumulation, so scores and gradients may differ slightly from full-precision PyTorch. Values outside ±65504 overflow when computed in `float16`.

`float32` and `bfloat16` inputs are converted to `float16` internally, and gradients are returned in the input dtype. On SciFact with `answerdotai/answerai-colbert-small-v1` in `float32`, scores differ from PyTorch's by at most 4.3e-3 and the nDCG@10 of the ranking goes from 0.7456 to 0.7436.

Real document embeddings contain many nearly tied tokens, so the kernel often picks a different one than PyTorch and a training gradient can flow to the other token. In a batch of 32 queries and 256 SciFact documents, the gradient to the query tokens differs from a `float64` reference by 1.4% (relative L2 norm), and the gradient to the document tokens by 80%. PyTorch's own paths differ too: 0.05% and 25% in `float32`, 3.3% and 110% in `float16`.

The fused path is skipped, and scoring falls back to PyTorch, for other or mismatched dtypes, devices other than `mps`, empty inputs, non-boolean query masks, execution inside `torch.compile`, unsupported GPU layouts or shader compilation, and a backward pass with gradients for the documents under `torch.use_deterministic_algorithms(True)` without `warn_only`. Double backward (`create_graph=True`) is not supported.

Inside Sentence Transformers the fallback scores exactly like the layer the kernel replaces, so scores and gradients are identical to scoring without the kernel. Without gradients it runs the scoring function of Sentence Transformers. When gradients are needed it runs a copy of that function that fills the masked similarities out of place, because the in-place fill adds a `CopySlices` node to the backward graph and makes PyTorch keep extra copies of the largest tensor. If Sentence Transformers changes how it fills them, the copy will follow. Used on their own, as in the quickstart, the layers run a PyTorch reference that returns the same scores.

## Support

Report issues in the [Hub discussions](https://huggingface.co/kernels/m4zar/maxsim-metal/discussions). Include your chip, macOS and PyTorch versions, input shapes and dtypes, and a minimal reproducer.

## Citation

Please credit the original kernel authors using the [upstream citation](https://github.com/hcompai/late-interaction-kernels#citation):

{% raw %}
```bibtex
@software{late_interaction_kernels_2026,
  author  = {Lac, Aurélien and Wu, Tony},
  title   = {{late-interaction-kernels}: Fused Triton kernels for late-interaction scoring},
  year    = {2026},
  url     = {https://github.com/hcompai/late-interaction-kernels},
}
```
{% endraw %}
