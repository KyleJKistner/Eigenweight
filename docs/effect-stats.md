# Exploratory margin effects

This analysis asks how far individual interventions move answer margins, and whether a predictor forecasts the signed changes on development requests. Keep this question separate from selecting a working edit, earning a positive private score, and transferring to a different parent model.

## Run offline

```python
import json
from pathlib import Path

from wsp.common import write
from wsp.effects_data import load_rows
from wsp.effect_stats import compare, describe

train, dev = load_rows("runs/effects")
write("runs/effects/description.json", describe(dev))
forecasts = json.loads(Path("runs/predictions.json").read_text())
report = compare(train, dev, forecasts, draws=4000, seed=0)
write("runs/effects/comparison.json", report)
```

Each key of the forecast object identifies an independently supplied model or ablation. Its value is an array with one row per development intervention and one signed prediction per prompt, in input order. The input may omit all identity rows. When present, the evaluator removes these rows by position. Use raw logit units and undo training normalization before passing forecasts. Pass an empty object to run only the statistical baselines.

Keep forecasts frozen before opening the development outcomes. The evaluator cannot detect a predictor trained on those outcomes or a valid-shaped array in the wrong order. Save intervention IDs, ordered prompt sources, model revision and training seed alongside every prediction file.

The evaluator rejects malformed layouts, duplicate record IDs, nonfinite inputs, held-out designs marked for training and overlaps between training and development in request ID, record ID, source, exact prompt or nonidentity intervention hash. If edited columns are supplied, it also checks subject, layer and column coordinates for disjointness. Identity hashes can recur because every no-op is the same intervention. Within a split, several interventions normally act on the same prompt.

## What moved

`describe` separates real interventions from unchanged-weight controls. Report `rows`, `requests`, `clusters` and `overall.sources` with the prompt × edit count `overall.n`. The same source can contribute to multiple measurements.

- The signed quantity is edited minus intact correct-versus-alternative logit margin. Its absolute value measures magnitude in the same units. The report includes means, population SDs, RMS and empirical quantiles. Positive and negative effects can cancel in the signed mean.
- `by_task` identifies the requested behavior. `by_skill` identifies the actual behavior being measured. For instance, a two-step request can also produce a one-step preservation measurement. Other breakdowns cover channel, proposal source, intervention family, factor and size.
- `flips` counts gains, regressions and the two unchanged correctness states from freely generated exact answers. It also compares mean absolute effects on changed and unchanged correctness. Two incorrect continuations may differ. Their boolean hit flags alone cannot identify a change of text.
- `repeat` compares a separate edited-minus-stock measurement against the first. It reports drift of each endpoint, the distribution of absolute effect discrepancies, correlation and sign or exact-value agreement. Repeats never double the sample size. Undefined correlations are null.
- `identity` records unchanged-weight outcomes, including any spurious movement. `noise_floor.p95_abs` is the larger of the empirical 95th percentile of absolute identity effects and the 95th percentile of active repeat discrepancies, using whichever is available. `above_fraction` counts strict exceedances. This diagnostic has no calibrated false-positive rate. Exact agreement in a deterministic run says little about differences across devices, precisions or batch layouts.

## Forecast errors

Only active training interventions enter baseline fitting. The reference predictors are zero change, the training mean for the measured skill, ridge on intervention metadata with a mean target for each channel, and the same ridge model augmented with summaries of signed weight sketches. Ridge uses only training-derived categories and standardization, excludes constant features, includes an unpenalized intercept and fixes the penalty at one.

Metadata includes requested task, family, proposal source, layer, factor, group size and a size-adjusted strength. Per-vector summaries include signed and absolute means, RMS, SD, extremes, and positive and zero fractions. Neither fit uses outcome fields as features. Contrast the real and reassigned numerical inputs under identical requests and slots. Also inspect the gap to the metadata baseline to check how much is predictable from the experimental design.

Read `metrics[model]` at two resolutions.

1. `per_example` scores individual signed predictions. MAE and RMSE use the original logit units. Bias is prediction minus observation. Sign accuracy conditions on nonzero observed effects, so a zero forecast misses each nonzero sign.
2. `skill_means` averages signed forecasts and measurements within each intervention and actual skill **before** taking errors. Each such pair contributes once. Positive and negative errors on different prompts may cancel. Compare this result with the individual errors.

Both views report unweighted averages of the skill-specific errors under `macro_skill`. An 8-target and 4-protected panel gives twice the per-example weight to the target channel. Grouping first by the two distinct skills gives each one vote per intervention. The `by_skill`, `skill_means_by_skill`, `by_channel`, `by_family` and `by_source` tables retain the individual breakdowns.

## Paired uncertainty and transfer

For each supplied model, `paired[candidate][reference][view][metric]` reports the reference error minus the candidate error. Positive values favor the candidate. Each 95% percentile interval recomputes both errors on the same resample, including the square root for RMSE. The model fits stay frozen.

Comparisons involving the `shuffled` predictor report point estimates only. Donors couple requests and can connect the entire panel. Ordinary request resampling would break those links.

The bootstrap links rows that share a request, prompt, prompt source or physical intervention. An entire connected component moves together. Within each stratum of components sharing the same task set, draw the original number of components with replacement. If any stratum has only one component, resample whole components without stratification and flag `stratified=false`. One independent component yields no interval. Point estimates weight individual observations and duplicate observations still affect the mean. Inspect the cluster count and the number of unique interventions. With eight requests, the empirical support is coarse. Intervals are exploratory, conditional on the subjects and fitted models. They do not adjust for multiple comparisons or estimate training variation.

`transfer.in_distribution` and `transfer.heldout_strength` repeat these metrics and contrasts for development interventions with the respective design flag. Both use exactly the same frozen fits. Check actual factor counts and directions by family. A legal-strength backoff can return a planned holdout to a training magnitude. `flagged_strength_also_in_training` counts those overlaps using absolute distance from factor one at matched family and size. Empty subsets report null. Novel requests, coordinates or strengths on one subject provide no evidence by themselves of transfer across model lineages.
