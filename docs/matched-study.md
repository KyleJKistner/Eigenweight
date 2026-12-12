# A smaller test of fresh examples versus replay

This exploratory study uses a single Qwen3-0.6B checkpoint and a new free Inkling 2 Mini adapter. It asks whether showing the programmer a second block of unseen neurons and prompts improves its forecasts more than revisiting the first block. It is independent of the [large learning curve](weight-signal.md) and the [editing comparison](pilot-design.md). It uses development panels from the single-neuron allocation. Treat those development cases as observed when making future choices. The reserved final panels remain separate.

## Protocol

| Phase | Training examples shown | Distinct candidate neurons seen so far | Optimizer steps since initialization |
| --- | ---: | ---: | ---: |
| Untrained | 0 | 0 | 0 |
| Shared parent | 64 | 64 | 8 |
| Fresh after the fork | 128 | 128 | 16 |
| Replay after the fork | 128 | 64 | 16 |

The shared phase runs once. Both branches restore its weights **and Adam state**. Each then receives eight batches of eight examples. Within each new block the presentation order uses the same permutation of candidate positions. The fresh branch changes both neuron identity and question set. Text lengths vary slightly. Check the usage ledgers before comparing costs. Independent forward calls do not update the optimizer.

A panel holds the task, layer and prompt set fixed. Each candidate scales one different output column by 0.5. The programmer sees the task, edit, and all three linked vectors via the [nine-level numerical representation](weight-signal.md). It receives no individual case inputs on this branch. It predicts two aggregate margin changes, one for the requested skill and one for the protected skill. Both output scales are fixed by the first 64 examples. Training minimizes mean squared error on the two normalized outputs using the paired-logprob readout.

Each panel measures four disjoint blocks of eight target and four protected prompts. All 48 cases use the same batch layout for every candidate. The first block reproduces the earlier stimulus set. The raw measurement retains every change, including zeros. For compatibility with the scorer, the loader averages the four blocks at each position. The resulting twelve numbers are intermediate fold means. The loader checks that aggregating them by skill recovers the exact means of all 32 and 16 cases.

Eight development panels cover lookup, carrying, copying and substitution, twice each. They provide 64 held-out candidates. The same candidate set is used at all endpoints. Only the fresh endpoint additionally gets swapped and masked evidence. The exchange pairs units within a panel by proximity of log scales. It swaps all three directions together while retaining the recipient's scales. Nothing from this study counts toward a private comparison.

## Collection and precision

Use the installation and authentication steps in the [README](../README.md). Use one fresh root for each study. Deploy this revision to an A100. The subject service launches separate FP32 and FP16 workers from the same pinned checkpoint. Program training and scoring run without a Colab assignment.

```sh
ROOT=runs/short-fork
colab new -s eigenweight --gpu A100 --high-mem
wsp deploy --session eigenweight
python -m wsp.fork_run collect --session eigenweight --root "$ROOT"
colab stop -s eigenweight
```

Training uses the FP32 measurements. The first eight training panels have a matched FP16 replay on the same GPU. The controller verifies each eight-panel transfer against its digest, then validates unit allocation, prompts, batch configuration and channel counts. Check `bank/reliability.json` for prompt sensitivity and precision error relative to the within-panel signal. Stop the assigned session even if a command fails.

For a CPU FP32 reference, provide a local directory containing the checked Qwen checkpoint. If both devices have completed collection, compare their FP32 results. A reference alone can supply the measurements by explicitly choosing `--source cpu` during fitting. The source locks with the run. There is no automatic switch between devices.

```sh
python -m wsp.fork_run reference --subject /path/to/Qwen3-0.6B --root "$ROOT"
python -m wsp.fork_run cross-device --root "$ROOT"
```

## Training and verification

Calibrate on disposable state and check the free tier and checkpoint storage on the active account. The fit requires a matching passed probe. The only supported configuration here is the free model with 24-hour checkpoints. Export any adapters needed beyond their hosted lifetime. A failed training call can replay up to four updates after a restart. Evaluation resumes from validated four-candidate records and accepts another forward batch size if needed. Use `--serial` to submit one job at a time. The order within each branch is fixed.

```sh
wsp probe --out runs/calibration
python -m wsp.fork_run fit --root "$ROOT" --probe runs/calibration/probe.json \
    --source a100 --seed 774 --rows-per-call 32
python -m wsp.fork_run score --root "$ROOT"
```

The offline score checks the run settings, both training histories, common parent and frozen prediction identities. The primary outcome is target MSE after subtracting the mean prediction error across the eight candidates of a panel. Constant forecasts tie zero. Report RMSE for scale, uncentered RMSE for calibration, the actual mean change achieved by choosing the highest-ranked candidate, and the same choice's protected effect. Zero uses the average candidate as the expected random choice. Positive MSE gains favor fresh training with correct evidence. Paired intervals use 10,000 whole-panel bootstrap draws within task. These descriptive intervals are conditional on the one seed, subject and four tasks. Two panels per task provide little independent replication.

For additional controls, `wsp.fork_controls.controls(train, held)` fits two ridge regressions directly to signed codes. One uses unit-normalized vectors. The second adds pairwise and three-way coordinate products. Each feature block is normalized, centered within its panel, and fit with a fixed penalty of one. The scale baseline uses only three log scales. For prompt sensitivity use `wsp.split_reliability.analyze(raw_groups)` on the raw measured panels. It resplits stimuli within each panel while holding candidates fixed. The resulting percentiles describe dependence on stimulus selection. They do not estimate uncertainty across training runs.

## Additional CPU checks

The first eight development panels happen to use the layers in the shared block. The second eight development panels cover the layers introduced by the fresh branch. They change the prompts and neuron identities again. To inspect this imbalance after the original design is locked, collect those eight panels and evaluate the same frozen checkpoints. This extension is exploratory and can only use the CPU reference. It saves separate results for the additional panels and for the union. The union contains the original panels and cannot count as an independent replication. No cases from confirmation are eligible.

For a CPU run, use the reference command above and fit with `--source cpu`. The optional `half` command measures the numerical discrepancy between CPU FP16 and FP32 on the first eight training panels. This comparison says nothing about error on GPU hardware. The supplementary evaluation makes hosted forward calls. The scoring and summary commands run locally.

```sh
python -m wsp.fork_run half --subject /path/to/Qwen3-0.6B --root "$ROOT"
python -m wsp.fork_balance collect --subject /path/to/Qwen3-0.6B --root "$ROOT"
python -m wsp.fork_balance evaluate --root "$ROOT"
python -m wsp.fork_balance score --root "$ROOT"
python -m wsp.fork_summary --root "$ROOT"
```

Inspect `selection.json` alongside the errors. It contains each panel's share of centered variance, the MSE advantage over a constant forecast when excluding each panel in turn, and counts of tied maximum predictions. The model picks the first candidate when scores tie. The zero baseline and the two fully masked signed-coordinate regressions give each candidate equal probability. In `candidates.csv` each row is a single held-out edit and each selected flag means that the model ranked the edit first by its forecast for the target. The measured effect on the protected skill follows that same choice. This decision analysis uses observed margin changes. It cannot establish that submitting any of these edits improves exact answers.

## Score the same forecasts on independently measured outcomes

If the run used `--source cpu` and both banks are present, use `python -m wsp.fork_summary --root "$ROOT" --gpu-replay` after the primary evaluation. The scorer checks every prompt digest, edited neuron, and encoded input under all three evidence conditions, including the direction swap. It then scores the saved CPU-study predictions against the A100 FP32 outcomes without new training or model calls. A mismatch stops this analysis. The replay tests dependence on measurement hardware. It shares the same requests and edits, so it supplies no extra examples for inference.
