# MaxSim Metal

Fused MaxSim scoring for Apple GPUs, distributed as a [Hugging Face kernel](https://huggingface.co/kernels/m4zar/maxsim-metal). The implementation provides inference and training layers for late-interaction models such as ColBERT. The algorithm follows [Late Interaction Kernels](https://github.com/hcompai/late-interaction-kernels) while the shaders are a separate Metal implementation.

## Use with Sentence Transformers

Install the kernel integration:

```bash
pip install "sentence-transformers[kernels]>=6.3.0"
```

Configure the MPS MaxSim layers explicitly:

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

The `version: 0` pin preserves the existing Hub release used by Sentence Transformers integrations. `trust_remote_code=True` is required because the publisher is not trusted by default. This MPS-specific mapping should not be used on CUDA.

## Direct kernel use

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

print(scores.shape)
print(paired_scores.shape)
scores.sum().backward()
```

## Benchmarks

These measurements are from separate local reports. They use different protocols and should not be compared across tables.

### Sentence Transformers example

Method: one documented example call, with the first Metal shader compilation included in the FP32 timing. Hardware: Apple M5 Max, MPS, PyTorch 2.15.0. Source: `PR4432-FINAL-CHECK.md`.

| Dtype | PyTorch reference | Metal | Maximum score difference |
| --- | ---: | ---: | ---: |
| FP32 | 0.019330 s | 0.622842 s | 0.000869750977 |
| FP16 | 0.001434 s | 0.001443 s | 0.000000953674316 |

### Training memory

Method: Sentence Transformers scorer integration, padded masks, FP32 forward and backward, peak allocator memory above the live input baseline, median of three rounds. Hardware: Apple M5 Max, macOS 27.2.1, PyTorch 2.15.0, MPS. Source: `PR4432-PICO-5000.md`.

| Shape | PyTorch main peak | PyTorch #4523 peak | Metal peak |
| --- | ---: | ---: | ---: |
| 16 × 5,000 | 2,580.0 MiB | 2,580.0 MiB | 2,571.1 MiB |
| 16 × 1,000 | 1,248.1 MiB | 629.3 MiB | 176.0 MiB |

### SciFact scoring and cached-contrastive training

Method: SciFact scoring over the cached queries and documents, plus cached-contrastive forward and backward. Seven timed repetitions, one discarded warm-up per arm, rotating arm order, medians. Hardware: Apple M5 Max, macOS 27.2.1, PyTorch 2.15.0, Sentence Transformers 6.4.0.dev0, MPS. Source: `KERNEL-VS-PRB-2026-12-04.md`.

| Workload | Dtype | ST main | PR #8870 | Metal kernel |
| --- | --- | ---: | ---: | ---: |
| SciFact scoring | FP32 | 1,789.775 ms | 478.434 ms | 126.368 ms |
| SciFact scoring | FP16 | 1,908.145 ms | 315.838 ms | 149.411 ms |
| SciFact scoring | BF16 | 2,267.410 ms | 345.158 ms | 177.163 ms |
| Cached-contrastive forward and backward | FP16 | 14.837 ms | 3.889 ms | 1.551 ms |
| Cached-contrastive forward and backward | BF16 | 58.309 ms | 12.564 ms | 5.850 ms |

The Metal scores are not bit-identical to the PyTorch reference in the reported comparisons. The largest reported SciFact maximum absolute score difference is 0.034134 for BF16, with 97.13% top-ten overlap. The cached-contrastive score differences do not establish gradient equality.

## Reproduction

The `benchmarks/` directory contains the runners:

- `python benchmarks/scifact.py` compares scoring with Sentence Transformers.
- `python benchmarks/training.py` measures forward, backward, and allocator peaks.
- `python benchmarks/training_quality.py` compares training quality with Sentence Transformers.
- `kernels benchmark .` runs the synthetic benchmark cases.

Run from a checkout with the kernel build available. The reports above record the measured setup and methodology.

## Limitations

- Metal and MPS only. Tested on macOS 26 or newer with PyTorch 2.11 or newer.
- Tested only on an Apple M5 Max. Other Apple GPUs and runtime combinations are not verified.
- FP16, BF16, and FP32 inputs are supported. The accelerated path uses half precision with FP32 accumulation, so scores and gradients can differ slightly from full-precision PyTorch. Near-tied document tokens can change the selected gradient path.
- The Metal-only build is not a CPU kernel. The CPU loader rejects it. Sentence Transformers falls back to its own PyTorch scorer on CPU.
- Double backward is not supported.

## License

Apache License 2.0. See [LICENSE](LICENSE).
