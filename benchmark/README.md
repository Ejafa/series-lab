# Cross-series JEPA and test-time training

Dataset selection • 31 December 2026 • Protocol draft, no experiments run

**Question.** With identical multivariate inputs, do shared writes from observed prediction errors improve forecasts beyond a frozen model and a local-only learner?

## First Colab check

Use ETTm1, all seven channels, 512 past observations and 96 future steps. At 15-minute sampling this is 128 hours of history and 24 hours of forecasts. Run a small training and validation smoke test first. Keep the test block locked. A 192-step forecast is the second horizon. Use the other three ETT files for replications, fitting separately. The hourly and 15-minute versions overlap in source and time. Do not pool one version into training while testing on the other.

**Proposed split.** For hourly files use consecutive 8,640 / 2,880 / 2,880 samples. Multiply by four for 15-minute files. These correspond to 12/4/4 blocks of 30 days. Exclude the remaining tail for this protocol. Fit per-channel scaling on training only. History may cross a boundary but the complete target window must lie within its scoring block. Use seeds 17, 29 and 43.

**Reference comparison.** Evaluate the last eligible window per file and horizon separately with train-standardized MAE. Match the original implementation’s exact target selection and end indices before claiming reproduction. The [original TimesFM paper](https://arxiv.org/pdf/2310.10688#page=7) also evaluated Monash and Darts.

**Main test.** Forecast all seven channels from every eligible origin, advancing one observation at a time. Cache the original prediction. Score only when its horizon has matured. Update memory using only targets observed by the next forecast origin. Never write the same transition twice. Reset adaptation state between datasets and evaluation folds. Minimize normalized MAE averaged equally over channels. Report MSE, update latency and peak memory as secondary measures. Use paired blocks of time for uncertainty because forecast windows overlap.

Compare persistence, seasonal naïve (repeat the last available day), DLinear, PatchTST, iTransformer and unmodified TimesFM-3. Report pretrained zero-shot, supervised and streaming scores separately. Keep the same information cutoff. Compare frozen JEPA, local TTT, shared TTT and source-shuffled shared TTT. Support transfer only if the paired MAE difference favors shared over both primary controls with confidence intervals excluding zero and the gain weakens after shuffling. Treat ETT as a diagnostic, not evidence of financial transfer.

## External checks

- Use the [multivariate fev-bench tasks](https://autogluon.github.io/fev/latest/benchmarks/fev-bench/) for broader validation. Keep their official windows and metrics. Separate any adaptation experiment from official zero-shot comparisons. Check for pretraining overlap.
- For finance, pilot six synchronized five-minute USDT pairs (BTC, ETH, BNB, SOL, XRP, ADA) with three-bar realized variance and QLIKE. Include rolling variance, EWMA and a lagged realized-variance regression. Reserve the cross-asset claim for a later multi-market panel.
- [TimesFM-3 evaluation](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/) also includes GIFT-Eval and TIME.

## Revisions

[ETT-small originals](https://github.com/zhouhaoyi/ETDataset/tree/main/ETT-small) are under data/. SHA256SUMS identifies the files and protocol. Run python3 audit.py from this folder to check integrity of timestamps and values. Check hashes with sha256sum -c SHA256SUMS. Model weights and code revisions remain to be pinned before the first run.
