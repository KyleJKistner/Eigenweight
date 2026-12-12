# Learning to forecast an edit

The exploratory study asks whether a programmer can predict a change in a subject's behavior given its weights, a proposed edit and a specific prompt. A failed search for accuracy improvements remains a useful baseline. It has no bearing on permission to fit this forecast. The [large comparison](pilot-design.md) retains its original decision rule and its own data and checkpoint lineage.

## Run a fresh study

Use the installation and authentication steps in the [README](../README.md). The commands below use Qwen3-0.6B in non-thinking chat mode. Choose fresh run directories and draw seeds for new cohorts. Repeating the same configuration and directory resumes saved collection blocks or forecast checkpoints. Use the same model and training settings for every matched evaluation.

First obtain a Colab A100, deploy the trusted subject service, and collect both datasets. The high-memory shape is optional. Shut down the session after collection, including if a command fails.

```sh
colab new -s eigenweight --gpu A100 --high-mem
wsp deploy --session eigenweight
python -m wsp.explore collect --session eigenweight --out runs/measure
python -m wsp.explore repair-collect --session eigenweight --out runs/repair
colab stop -s eigenweight
```

The controller can now train on Tinker while the subject is offline. Run the [continuous-loss probe](forecast.md) on a disposable client before using a new backend configuration. Check that gradients are finite and nonzero and that loss improves. The exploratory entry point does not import a pilot or automatically enforce the calibration step.

```sh
wsp probe --out runs/calibration
python -m wsp.explore fit --data runs/measure --out runs/forecast
python -m wsp.explore untrained --data runs/measure --out runs/base
python -m wsp.explore analyze --data runs/measure --out runs/stats \
    --predictions runs/forecast/predictions.json runs/base/predictions.json
python -m wsp.explore repair-fit --data runs/repair --out runs/repair-fit
```

The default is the free Inkling 2 Mini model. For a separate paid study the three hosted commands accept `--allow-paid --model thinkingmachines/Inkling-2-Small` or a supported base checkpoint. The encoding checks the tokenizer's numerical vocabulary. New model settings require fresh output directories. Training states and samplers expire after 24 hours by default. Retain exports separately.

Redeploy the same subject for independent grading. A second collection with the same draw seed in a fresh directory measures reproducibility. Keep hardware and runtime metadata. A new deployment can have different runtime versions. Repair grading checks the original design and exact observations before it accepts actions.

```sh
colab new -s eigenweight --gpu A100 --high-mem
wsp deploy --session eigenweight
python -m wsp.explore repair-evaluate --session eigenweight --data runs/repair \
    --actions runs/repair-fit/actions.json --out runs/grading
python -m wsp.explore collect --session eigenweight --out runs/repeat
colab stop -s eigenweight
python -m wsp.explore repeat --data runs/measure --repeat runs/repeat --out runs/audit
python -m wsp.explore analyze --data runs/measure --repeat runs/repeat --out runs/stats \
    --predictions runs/forecast/predictions.json runs/base/predictions.json
```

For an independent local measurement, substitute `--subject /path/to/checkpoint --device mps` or `--device cuda` for the session. The audit reports unmatched interventions when hardware affects discovery. Regrading requires the same proposals and observables in the same order. It keeps all forecasts and baseline fits fixed and scores against the repeated labels. Repeats share the same cases and do not increase statistical sample size.

## What the programmer receives

* Each of four skills has four training and two development requests by default. Each request gets twelve separate discovery prompts, eight target prompts and four preservation prompts. The development draw uses the next seed. A fixed hash separates candidate units by split before ranking.
* Each of two sampled layers receives single-column and four-column scale edits, with matched random and guided choices. Guidance ranks the mean absolute final-position activation on discovery prompts times the outgoing column norm. The validator may reduce the strength of an illegal proposal. Record every backoff. Half the active development rows use planned unseen strengths. Each request also includes one unchanged control.
* The evidence includes signed projections of the matching gate and up rows and outgoing columns. The same twelve fixed random directions are used for all units. Additional fields describe elementwise gate and up interactions, cosines, log norms and pairwise outgoing similarities. Each quantized coordinate occupies one token. These sketches discard information. The native continuous reader remains a separate [experimental branch](training.md).
* For each case the programmer sees its skill, channel and input before a prediction slot. Later slots can attend to earlier prompts. The answer key, foil, measured logits and correctness flags are withheld. Banks without case prompts use [means by skill](forecast.md). The individual prediction path rejects missing inputs.
* The verifier measures the correct token's logit minus the alternative's at their first divergence. The target is the edited margin minus the intact margin. Exact-match correctness comes from separate free generation. A positive change can leave an answer wrong. A gain on the target can accompany damage on another case.
* Training uses the difference of two next-token log probabilities with a squared-error loss, normalized by the training root mean square. The default rank-8 fit visits each active row once in batches of eight. Neither the identity controls nor development trajectories supply gradients. There is no requirement to find a beneficial exact-match edit first.

## Read the outputs

Use [effect statistics](effect-stats.md) to compare the frozen model against zero, the training skill mean, two ridge models, untrained Mini and a shape-matched permutation of the numerical evidence. The permutation requires a different request and different evidence for each donor. Treat it as a diagnostic. With dependencies between donors, request-level resampling alone can overstate precision. Report held-out strengths separately. Use fresh draws after tuning.

The controller records charges in `usage.jsonl` and command wall time in `commands.jsonl`. Each request includes subject call counts, case counts, read budgets and timings. Block receipts include transfers. Forward and gradient-bearing positions for the custom objective are separate entries. Compare these counters with actual provider billing. Colab compute units depend on the assigned session.

The [repair curriculum](repair.md) trains a separate programmer using verified restorations and clean controls. Report every draw and invalid submission. Continue with [novel editing, deletion, addition and composition](curriculum.md) on fresh cohorts. The [online comparison](online.md) needs variation in verified rewards from repeated attempts on training requests. Variation in margins alone cannot establish that condition.
