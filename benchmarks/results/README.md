# Benchmark results

Sanitized, versioned results behind the benchmark tables in `README.md` and `CARD.md`.
All timings and peaks were measured on an Apple M5 Max with MPS, macOS 27.2.1,
Python 3.12.13, PyTorch 2.15.0 and `kernels` 0.17.3, on AC power. Each file records its
own environment block, method and reproduce command; the runner logs are not committed
(only the numeric results), and the large SciFact embeddings are kept out of the repository.

| File | Table it backs | Reproduce command |
| --- | --- | --- |
| `example_comparison.json` | `README.md` "Documented usage example" | `HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python benchmarks/example_comparison.py` |
| `memory.json` | `README.md` "Training memory" | three `python benchmarks/report_memory.py --arm <main\|pr4523\|kernel>` runs, then `--consolidate` (see file) |
| `scifact_scoring.json` | `README.md` "SciFact scoring and cached-contrastive training" (scoring rows) | `HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python benchmarks/reproduce_report.py` |
| `cached_training.json` | `README.md` cached-contrastive forward+backward rows | `HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python benchmarks/reproduce_report.py` |
| `card_performance.json` | `CARD.md` "Performance" table | `python benchmarks/scifact.py` |
| `card_training.json` | `CARD.md` "Training" table | `python benchmarks/training.py` |
| `card_training_quality.json` | `CARD.md` "Training quality" table | `python benchmarks/training_quality.py` |

`example_comparison.json` and `memory.json` were measured in this checkout;
`scifact_scoring.json` and `cached_training.json` are the recorded three-arm measurement
(ST `main` and PR B checked out from the pinned commits, kernel from Hub `version=0`);
the three `card_*.json` files record the kernel's own published measurements. The runner
scripts save their own raw outputs (embeddings, per-dtype score tensors, machine
snapshots) under this directory; those are git-ignored.
