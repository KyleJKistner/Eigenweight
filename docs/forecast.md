# Forecasting with Tinker

The hosted experiment uses two next-token log probabilities as a scalar readout. This tests whether forecasting effects helps a text-based tool agent. It leaves the separate question about a learned projection of raw weight vectors to the [local reader](training.md).

## What enters the model

Use the same bank, parent checkpoint, tokenizer, renderer, row order, step schedule, seeds and adapter settings for all three arms. Each row carries the request, tool observations available before the proposal, and the proposed action. The model sees neither the measured score nor the measured margins. Training targets stay in the Python callback.

Supply `prefix_ids` for a fully rendered pre-action prompt, including any assistant header. Supply `action_ids` when the sampled token boundaries matter. Otherwise the adapter encodes `text` with a newline-delimited action header followed by the raw `action` string. This path ignores `slices`. Include permitted numerical summaries in the pre-action text. The tokenizer can expose either `encode_ordinary` or a Hugging Face compatible `encode`.

Each sequence ends with a score probe and five fixed positions for every example slot. The panel width comes from the training bank. Ordinary, failed and paired edits share this layout. No marker changes with arm, score, label availability or hidden case identity. Overlong inputs raise an error before submission.

Each probe reads the difference of two next-token log probabilities at the same prefix. The common normalizer cancels. The pair consists of the first distinct single-token pair available in a fixed list, starting with A and B. All heads share the language model vocabulary. This is an implementation choice for the hosted API.

## Targets and checks

Each row needs a finite `score` in percentage points, including the rejection floor. Put each measured margin tuple in `endpoints` in stable panel order. Use an empty list for an unmeasured action, or a null slot to preserve ordering. For an ordinary edit supply `[m, edited]`. For a paired measurement supply `[m, a, b, j, c]`. The effects arm uses `[m, edited - m]` and `[m, a - m, b - m, a - j - m + b, a - c]`.

Compute `forecast_stats` once on training rows. It uses population means and standard deviations per slot and column, with scale one for constant or missing targets. Save these statistics with the checkpoint. Compute the direct squared error and the mean squared error over measured auxiliary targets for each row. Average rows equally. Direct uses zero auxiliary weight. Effects and endpoints each use one. A failed edit with no margins contributes its direct error. Auxiliary predictions for unmeasured positions are unconstrained.

The [SDK custom loss](https://tinker-docs.thinkingmachines.ai/tinker/losses/custom/) uses an extra forward pass and a forward/backward pass. The report gives the two position counts separately, before platform-specific padding. `probe_gradient_l2` measures the gradient with respect to selected log probabilities. The optimizer metrics, when provided, refer to the hosted optimizer. The `batch_sha256` hash covers token IDs, probe locations and target pair. Require matching hashes for paired minibatches across arms.

## Integration

Use a disposable training client for `forecast_probe`. It takes optimizer steps on two synthetic rows and checks the final loss on those same rows. Inspect the loss trace, finite nonzero gradients and final improvement before any large run. Create fresh client state for the study. If the SDK rejects a submitted custom loss, follow its [recovery guidance](https://tinker-docs.thinkingmachines.ai/tinker/losses/custom/) with a new client and a saved checkpoint.

```python
from wsp.forecast import forecast_batch, forecast_evaluate, forecast_predict
from wsp.forecast import forecast_probe, forecast_stats, forecast_step

probe = forecast_probe(disposable_client, tokenizer, optimizer_params)
assert probe["improved"] and probe["gradients_nonzero"]

stats = forecast_stats(training_rows)
data, positions, ledger = forecast_batch(tokenizer, minibatch, stats)
metrics = forecast_step(client, tokenizer, optimizer_params, minibatch, stats, arm="effects")
assert metrics["batch_sha256"] == ledger["batch_sha256"]
predicted = forecast_predict(client, tokenizer, unlabeled_candidates, stats, arm="effects")
calibration = forecast_evaluate(client, tokenizer, development_rows, stats, arm="effects")
```

`forecast_predict` needs no score or endpoints. Its direct predictions are in percentage points. `forecast_evaluate` reports score error, signed bias, and auxiliary RMSE in each target's units. Use these for calibration. The primary decision depends on independent verified edits.

Run `python -m pytest tests/test_forecast.py` with Tinker installed. The tests exercise the SDK's own client-side gradient conversion without contacting the service. They compare gradients against an independent full-logit computation, check exact masking and validate learning on a trainable local fixture. These tests measure implementation correctness only.
