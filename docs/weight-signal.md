# Does the direction of a neuron's weights help?

This optional diagnostic uses one frozen Qwen3-0.6B and free Inkling 2 Mini. It tests the value of exposing the programmer to more distinct neurons while holding the number of updates fixed. Its reserved panels are internal to the diagnostic. They cannot open the original editing experiment or replace the [exploratory per-example forecast](exploration.md).

## Measurement

Each panel holds the task, layer, prompts and intervention strength fixed. Choose eight different MLP units without using their effects. Halve one output column at a time, returning the subject to its intact state between trials. Reserve eight possible replacement units in advance. Each batch of eight panels requires 864 prompt margins if every candidate is legal. All candidate and reserve coordinates are unique within this diagnostic. The four tasks and 28 layers recur.

The subject sees eight target and four protection prompts. The margin is the logit of the correct token minus the alternative at their first divergence, conditioning on any common prefix. A token can include several characters. For addition the alternative omits a carry or adds a spurious carry. For substitution it copies the original string. A copying foil changes a seeded character. The original benchmark retains its original answers, alternatives and exact-match parser.

The programmer sees the task, layer and edit alongside three linked 1,024-coordinate vectors. The gate and up vectors are rows and the down vector is a column. Each role includes its RMS scale and one digit per ordered coordinate, rounded in units of 0.75 RMS and clipped at ±3 RMS. The zero code is 4. The programmer receives no case inputs in this branch and predicts two means, one per skill. Its targets are the edited minus intact margins averaged over the appropriate cases. Both outputs use the calibrated two-token log-probability difference. The first 1,024 candidates set both RMS normalization factors.

## Collection and inspection

Use a fresh root and a newly deployed Colab service from this revision. A previously running worker may lack the method. Keep the controller and Tinker credentials off the GPU. Inspect a training shard before scaling.

```sh
ROOT=runs/weight-signal
colab new -s eigenweight --gpu A100 --high-mem
wsp deploy --session eigenweight
python -m wsp.signal_run collect --session eigenweight --root "$ROOT" --split train --panels 8
python -m wsp.signal_report --root "$ROOT" --inspect-train 8
colab stop -s eigenweight
python -m wsp.signal_report --root "$ROOT"
```

Check how many changes are exactly zero, the spread across units within each panel and the correlation between alternating halves of the prompts. Weak agreement indicates sensitivity to the sampled inputs. Repeat measurements at higher precision when changes approach the scale of rounding. A null result can reflect noisy targets, the codec, the limited context of one unit, or insufficient training.

The budget command reads training and development timing records only. It projects cumulative time from observed calls, excluding deployment, checkpoint management and idle time. Unknown projections remain null. It never initiates an API call. Each requested panel count is cumulative in multiples of eight. Resume with the same root and subject configuration. Independent collections get separate remote directories.

## Matched training

For the first milestone use 128 training panels and 64 development panels. Stop Colab when collection completes. Use a passing free Mini calibration report from `wsp probe`. Check account storage before a persistent run. The flag below records that operator check. It performs no billing query. There is no fallback to a priced programmer.

```sh
python -m wsp.signal_run fit --root "$ROOT" --probe runs/calibration/probe.json \
    --verified-free-storage --arm fresh --seen 1024
python -m wsp.signal_report --root "$ROOT" --seen 1024
```

At 2,048, 4,096 and 8,192 candidate presentations, collect cumulative training panels equal to presentations divided by eight. Fit both `--arm fresh` and `--arm repeat` with the same seed and milestone. The first continues through new units and new prompts. The second restores the 1,024-example parent **with its optimizer** and cycles over that same block in shuffled order. The change in prompt diversity travels with neuron diversity. The contrast cannot isolate one from the other. Both arms take one step per four examples. Compare actual token totals because scale strings and instructions vary in length. Checkpoints last 24 hours by default. Budget enough time to fork from the common parent while it is still available. An interruption can require repeating steps since the last 512-presentation checkpoint. Held-out forwards cache four candidates at a time. The optional `--eval-rows 32` groups more candidates per forward without changing optimizer batches. The budget command uses the logged candidate counts to estimate evaluation time.

The first collection of the 256 reserved panels requires both frozen 8,192 endpoints. It locks further fitting in this directory. Use `--split confirm --panels 256` for that collection, run `confirm` in place of `fit` for each arm at 8,192, then run `python -m wsp.signal_report --root "$ROOT" --seen 8192 --confirm`. The offline report checks both checkpoint identities, the training blocks, the panel digests and the frozen predictions. Digests detect accidental changes. Keep a trusted copy of the records.

## Interpretation

Subtract the mean residual across the eight candidates within each panel, then compute the target mean squared error. This tests whether the predictor distinguishes candidates with the same layer and task. Any constant forecast ties zero. Keep protected error and the effect of choosing the predicted best candidate separate.

The controls retain the neuron's scale while exchanging entire signed triplets between units of similar scale or masking every coordinate. A training-only ridge regression on the three relative log scales and the zero prediction provide additional comparisons. The reported gain is control MSE minus correct-evidence MSE. Resample panels within task, keeping all eight candidates together. At the final endpoint the proposed criterion for a lead is a positive lower paired 95% bound against repeat training, exchanged directions, scale regression and zero. The intervals are conditional on one fit and subject. Even a positive result needs a fresh seed and checkpoint. No outcome authorizes a paid model or changes the original three-point pilot rule.
