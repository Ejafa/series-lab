# ETTm1 on one Colab T4

Run from the repository root on Linux with the smoke dependencies installed. Use a fresh output directory per study. Install the optional W&B dependencies and supply credentials through the runtime environment for online tracking.

    python -m benchmark.full --check-all-seeds --out results/queue-check
    python -m benchmark.full --out results/full-parallel --wandb online

The queue runs up to seven jobs at a time and fills a slot whenever a worker finishes. Each model and seed has its own output directory and tracking run. Repeat the command with the same revision and output directory to skip completed jobs. Interrupted jobs restart from their seed. Use --workers 1 for serial execution or --workers 9 to start the full matrix together. Keep the short checks separate from full runs.

## Timing comparison

Revision c2cb85f, standard T4 with two CPU cores, AdamW, batch 32, 512 input steps and a 96-step forecast. Each row measures one pass over nine shortened jobs after warming the pool. Each job trains one epoch on a subset of training windows, scores 129 validation windows and saves and reloads its checkpoint. No test scoring or W&B uploads. Warm workers that are idle can still hold GPU memory.

| Concurrent jobs | 32 steps per job (s) | 128 steps per job (s) |
|---:|---:|---:|
| 1 | 4.72 | 12.24 |
| 2 | 4.62 | — |
| 3 | 4.63 | — |
| 4 | 3.99 | 10.55 |
| 5 | 3.34 | 9.34 |
| 6 | 3.24 | 9.44 |
| 7 | 3.25 | 8.99 |
| 8 | 4.60 | 9.92 |
| 9 | 3.67 | 11.24 |

Seven was fastest on the longer sample and close to six on the shorter one. The exact ranking may vary. Repeat timings before applying this default to other hardware or larger models.

    python -m benchmark.throughput --out results/speed --steps 32 --levels 1 3 6 9 2 4 5 7 8
    python -m benchmark.throughput --out results/longer --steps 128 --levels 9 6 1 7 5 8 4
