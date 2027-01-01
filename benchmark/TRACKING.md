# Monitor the ETTm1 smoke test

From the repository root on a CUDA runtime, install the optional tracker and try it offline.

```sh
python -m pip install -r benchmark/requirements-smoke.txt -r benchmark/requirements-wandb.txt
python -m benchmark.smoke --wandb offline --out results/offline-check
```

For a live dashboard, provide WANDB_API_KEY through the runtime's secret environment. Keep it out of source, command arguments, notebook cells and logs. Set WANDB_ENTITY and WANDB_PROJECT if needed. Check project visibility before sending metrics. The default project is series-lab.

```sh
python -m benchmark.smoke --wandb online --out results/live-check
```

Open the printed run URL, also saved in tracking.json. Each invocation logs both models in sequence. Watch train_mse, gradient_norm and progress_pct for each model. Validation MAE and MSE, peak GPU allocation, elapsed seconds and checkpoint reload status appear after each model finishes. System sampling may miss very short runs. Use --log-every 10 for longer runs. Timing includes logging overhead.

Without --wandb the tracker stays disabled. Use a fresh output directory per run. Keep metrics.json and checkpoints before releasing Colab. The tracker sends configuration and metrics, with no automatic dataset or checkpoint upload. For offline runs, retrieve the wandb/offline-run-* folder before shutdown if you want to sync it later with wandb sync.
