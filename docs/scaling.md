# Does next-weight prediction learn anything at small scale?

This dry run needs no Tinker account and no GPU. It trains small causal transformers from scratch to predict the next weight token of public checkpoints, and measures how much of what they learn belongs to the weights. It answers two questions before a hosted run is paid for. How much signal does next-weight prediction hold in a given way of writing weights down? How does that signal move with reader size, data and context? It does not test Inkling, Qwen3 or the edit forecasts of the [single-neuron diagnostic](weight-signal.md).

## Measurement

One sequence is one MLP unit: the row it reads with, its bias and the column it writes with. Both vectors appear on the same 32 coordinates. Each value is one of nine level tokens, in steps of 0.75 RMS and clipped at three, as in the hosted codec. Values are scaled by the RMS of the view. Scale, bias, width and relative depth each take one header token.

```
<start> <width> <depth>  IN <scale>  OUT <scale>  <bias>  r1 w1  r2 w2  ...  r32 w32
```

A view chooses the coordinates. `raw` takes random residual coordinates. `spectral` takes the leading principal axes of what the feed-forward blocks read and write. `token` projects onto the embeddings of 32 vocabulary entries drawn from the 1,024 most frequent, and names each one with an input token. `common` always shows the same 32 most frequent entries. The eight units of a group come from one layer and share their coordinates. The `blocked` layout writes all reads before all writes. `interleaved` alternates them.

Every run has twins trained and scored on a scrambled copy of the same units. The reported gain is twin bits minus real bits per coordinate on held-out units, paired by group, with a bootstrap over groups.

| Control | What it changes | What the gain over it means |
| --- | --- | --- |
| `pair` | Each write vector, with its scale, moves to another unit of the group | What reading a unit's input says about its output |
| `mix` | Each coordinate takes its value from a different unit of the group | Everything one unit's coordinates say about each other |
| `coord` | Coordinates of each vector are permuted | Everything that depends on where a value sits |
| `noise` | Each vector becomes a random direction of the same length before the view | What the unit adds to what the view's axes impose on any vector |

The `noise` control matters for token views. Vocabulary embeddings overlap, so the projections of any vector onto them predict each other. A reader can learn that geometry without learning anything about a unit.

Readers train on 20 of Google's 24 BERT miniatures. Three tiers of held-out units score them: units of the training checkpoints, four miniatures never trained on, and checkpoints from other recipes. Token views need the shared uncased vocabulary, so their third tier is BERT-base, MiniLM and ELECTRA-small.

`wsp.scaling.yardstick` gives a reference level for the raw view. It scores an ideal reader that models each unit's read and write pairs with one correlation, with and without updating on the unit's earlier pairs. It locates the trained readers. It is not a bound.

## Running

Extract the units once. The default source is the Hugging Face hub. A mirror that names root models `name-pytorch_model.bin` takes `{flat}` in the template. Downloads are parsed with `weights_only=True` and deleted after extraction.

```sh
ROOT=runs/scaling
python -m wsp.zoo --root "$ROOT/zoo"
python -m wsp.scaling --root "$ROOT" --arms base size data --workers 4
python -m wsp.scaling --root "$ROOT" --report
```

`--list` prints the jobs of the chosen arms without running them. Each job writes a trace with one line per evaluation while it trains, then a summary, per-unit scores and the reader's weights. Finished jobs are skipped on the next call. Draws are deterministic and cached under the root. One job uses one thread.

## Reading results

`--report` prints one row per real run: held-out bits by tier, the share of write energy the reader explains, and the paired gain against each control that was run for the same view. A twin that still learns has to match the run in size and training units. That holds for every `noise` twin, and for `pair` twins outside the raw view. `reference` returns nothing when no such twin exists, and the gain stays empty.

`Job(score="write")` puts the training loss on write coordinates only. Scoring is unchanged.

## Results of 15 December 2026

Readers have 100,000 parameters unless stated. A run is 16,000 steps of 64 sequences, 74 million tokens. Gains are bits per coordinate on held-out units of the four unseen miniatures, with 95% intervals over groups. A write coordinate costs the twin 2.46 bits.

| Run | Gain |
| --- | --- |
| Raw view, writes | 0.075 (0.067 to 0.084) |
| Raw view, reads | 0.001 |
| Ideal reader in context, and from its prior alone | 0.070 and 0.027 |
| Same seed, learning rate halved and doubled | 0.071 and 0.075 |
| Two other seeds | 0.043 and 0.043 |
| The same two seeds with the loss on writes only | 0.041 and 0.068 |
| 7,000 and 25,000 parameters, and 200,000 in four layers | 0.036, 0.040 and 0.042 |
| Sixteen checkpoints of other recipes added to training | 0.038 |
| Same seed with 4,000, 16,000 and 64,000 training units | 0.021, 0.065 and 0.074 |
| Blocked layout | 0.001 |
| Token view with names, against `pair` | 0.071 (0.064 to 0.079) |
| Common view against `mix`, reads and writes | 0.340 and 0.353 |
| Common view, `noise` twin against `mix`, reads and writes | 0.203 and 0.206 |
| Common view against `noise`, reads and writes | 0.137 (0.122 to 0.154) and 0.148 (0.129 to 0.166) |
| The same at 7,000 and 25,000 parameters, writes | 0.143 and 0.137 |
| The same with 4,000, 16,000 and 64,000 training units, writes | 0.119, 0.142 and 0.150 |

- Raw coordinates hold one feature a reader can learn: the correlation between a unit's read and write vectors. A reader that finds it matches the ideal reader checkpoint by checkpoint, from 0.141 at width 128 to 0.041 at width 768.
- Every run first reaches about 0.04 from a family-wide prior. Whether it went on to read each unit in context depended mostly on the seed. One seed did at three learning rates and from 16,000 training units up, after 13 to 39 million tokens. Two others did not in 74 million. With the loss on write coordinates only, one of those two did after 46 million tokens.
- The blocked layout learns nothing with paired coordinates 35 tokens apart. `weight_signal.inputs` puts them at least 1,024 apart.
- In the common view 0.20 of 0.35 bits belong to the axes. What the unit adds does not grow with reader size from 7,000 to 100,000 parameters, or with training units from 16,000 up. It falls to about 0.05 on the 768-wide miniature and on the third tier.
- GPT-2 and T5 score below the twin, at -0.021 and -0.031, because their scale and bias tokens lie outside the training range. With those tokens set to training medians the gains are 0.046 and 0.008. The ideal reader gets 0.045 and 0.011.

## Limits

The units are MLP neurons of checkpoints published before late 2020. No attention heads, embedding rows, Qwen3 or hosted model were tested. A sequence holds one unit, so nothing here measures what units or layers say about each other. Intervals cover the held-out panel and not the training seed, and the seed decided which level a raw run reached. The plan holds 72 jobs and 35 of them ran. Views of 8 to 128 coordinates, several units per sequence, the spectral view, the checkpoint-count arm, the smaller steps of the families arm, two more seeds, a learning rate of 0.002 and the two largest readers were not run.
