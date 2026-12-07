# Benchmark results

Sanitized, versioned results behind the benchmark tables in `README.md` and `CARD.md`.
All timings and peaks were measured on an Apple M5 Max with MPS, macOS 27.2.1,
PyTorch 2.15.0. AC power is stated only where the file records it under `env.power`; the two files that do not
record it are marked "not recorded". The `kernels` loader version is per file, in the table below. Most files record
their own environment block, method and reproduce command; `scifact_scoring.json` and `cached_training.json` do
not record the command used at measurement time, so the command shown for them is the reproduction recipe. The
runner logs are not committed (only the numeric results), and the large SciFact embeddings are kept out of the
repository.

Environment for every row: Apple M5 Max, macOS 27.2.1, PyTorch 2.15.0, AC power where the file records it
(`scifact_scoring.json` and `cached_training.json` do not record power). The `kernels` column is the loader version
recorded in each file. Reproduce commands run from the repository root: the `README.md` rows in the environment
under [Reproduction commands](../../README.md#reproduction-commands), the `CARD.md` rows in the environment set up
by the `pip install` line above each CARD table.

| File | Table it backs | `kernels` | Reproduce command |
| --- | --- | --- | --- |
| `example_comparison.json` | `README.md` "Documented usage example" | 0.17.3 | `HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "$WORK/py/bin/python" benchmarks/example_comparison.py` |
| `memory.json` | `README.md` "Training memory" | 0.17.3 | `"$WORK/py/bin/python" benchmarks/report_memory.py --arm main\|pr4523\|kernel ...`, then `--consolidate` (full commands in `README.md` above the table) |
| `scifact_scoring.json` | `README.md` "SciFact scoring and cached-contrastive training" (scoring rows) | 0.17.3 | `MAXSIM_MAIN_SOURCE="$WORK/st" MAXSIM_B_SOURCE="$WORK/st-prb" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "$WORK/py/bin/python" benchmarks/reproduce_report.py` |
| `cached_training.json` | `README.md` cached-contrastive forward+backward rows | 0.17.3 | `MAXSIM_MAIN_SOURCE="$WORK/st" MAXSIM_B_SOURCE="$WORK/st-prb" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "$WORK/py/bin/python" benchmarks/reproduce_report.py` |
| `card_performance.json` | `CARD.md` "Performance" table | not recorded | `python benchmarks/scifact.py` |
| `card_training.json` | `CARD.md` "Training" table | not recorded | `python benchmarks/training.py` |
| `card_training_quality.json` | `CARD.md` "Training quality" table | not recorded | `python benchmarks/training_quality.py` |

`example_comparison.json` and `memory.json` were measured in this checkout;
`scifact_scoring.json` and `cached_training.json` are the recorded three-arm measurement
(ST `main` and PR B checked out from the pinned commits, kernel from Hub `version=0`);
the three `card_*.json` files record the kernel's own published measurements. The runner
scripts save their own raw outputs (embeddings, per-dtype score tensors, machine
snapshots) under this directory; those are git-ignored.
