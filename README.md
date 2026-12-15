# Eigenweight

Eigenweight trains a programmer to inspect frozen neural networks, try small changes on practice cases and leave behind weights that can run independently. The experiment asks whether predicting how an intervention changes model behavior improves the programmer's edits on unfamiliar networks.

**Release status** · The tools path has run end to end with Tinker and a Colab A100. Two initial 32-request development screens found zero mean improvement from fixed search. The gate for the larger comparison remains closed. Exploratory forecasting and blind repair can proceed independently. A first short Mini fit did not beat a zero-change forecast on held-out requests. There is no claim of generalization or benchmark performance.

## Architecture

| Component | Responsibility |
| --- | --- |
| [Controller](wsp/cli.py) | Locks experimental settings, issues bounded calls, meters usage and resumes from local records |
| [Tinker programmer](wsp/tinker_backend.py) | Renders native prompts, samples code, fits rank-8 attention LoRA adapters and saves training and sampling states |
| [Subject service](wsp/remote.py) | Keeps frozen weights, interventions, training data generation and evaluation on the Colab GPU |
| [Tool interface](wsp/environment.py) | Exposes metered tensor inspection, audited numerical expressions, practice feedback, revision and submission |
| [Verifier](wsp/verifier.py) | Validates the full change against clean weights, generates answers without gradients, saves and reloads standalone checkpoints |
| [Evaluation](docs/evaluation.md) | Pairs requests, scores gains and regressions, locks lineages, computes power and uncertainty independently of the training client |

The sampling policy receives a task, shape information and authorized observations. The trusted driver owns the experiment and the verifier. Text from a sampled program passes through a bounded Python expression interpreter. The driver never executes it as arbitrary Python. No Tinker credential is sent to Colab.

The hosted comparison uses the tools interface. [Numerical and hybrid readers](docs/training.md) form a separate branch, with [matched replay](docs/replay.md) of correct, masked and reassigned inputs. The original confirmatory hybrid analysis and the tools analysis have separate design locks.

## Installation

Use Python 3.12 in a fresh virtual environment. Install the [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) separately on the controller for hosted subjects. The tested local dependency snapshot is in [requirements-macos.txt](requirements-macos.txt). It targets macOS. The Colab runtime uses its own CUDA build of PyTorch.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
wsp --help
```

A disposable CPU check uses tiny randomly initialized subject weights. It does not submit training or sampling calls. The tokenizer and renderer may need network access on first use.

```sh
wsp collect --subject tiny --small --out runs/check
wsp prepare --bank runs/check
```

## Live integration on the free Mini tier

Authenticate the Tinker and Colab CLIs on the controller. Use a fresh output directory for each distinct run. Only deployment, collection and interactive evaluation need the GPU. Training and sampling default to `thinkingmachines/Inkling-2-Mini:peft:65536:free`. The [Tinker free tier](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/) has rate limits and requires a positive prepaid balance. Colab uses compute units separately.

```sh
wsp probe --out runs/probe
colab new -s eigenweight --gpu A100
wsp deploy --session eigenweight
wsp collect --session eigenweight --small --out runs/link-bank
wsp prepare --bank runs/link-bank
wsp integration --session eigenweight --bank runs/link-bank \
    --probe runs/probe/probe.json --out runs/link
colab stop -s eigenweight
```

Stop the assigned session when finished, including after an interrupted command. Deployment checks the GPU and the pinned Qwen3-0.6B weights. For a different compatible public subject use a new session with `deploy --repo OWNER/MODEL --revision COMMIT --sha256 HASH`. Use the full 40-character commit and the [safetensors fingerprint](wsp/rendering.py). Colab downloads no remote model code. The pilot remains pinned to Qwen.

The [continuous-loss probe](docs/forecast.md) checks nonzero gradients and improvement on two disposable examples before the live forecast stage. It reads two next-token log probabilities per scalar position and trains their difference against a standardized real-valued target. The small integration run creates fresh state and performs one update each of continued pretraining, tool warm-up, direct plus effects forecasting and supervised imitation. It then saves, reopens and samples the adapter on a reduced development panel. This run is excluded from the primary comparison.

## Exploratory forecasting and repair

Follow the [exploratory study](docs/exploration.md) to collect random and guided edits, record continuous logit changes, fit Inkling 2 Mini, and compare correct and shuffled weight evidence on held-out prompts. Each forecast sees its input. The [blind repair exercise](docs/repair.md) uses damaged checkpoints and clean controls. The [curriculum](docs/curriculum.md) describes later editing tasks and how to check for informative rewards.

The [single-neuron diagnostic](docs/weight-signal.md) uses all 3,072 signed weight coordinates at nine levels and compares exposure to new neurons with replay of the same training examples. It has separate checkpoints and its own held-out panels. A [shorter matched comparison](docs/matched-study.md) measures the same interventions in higher precision with 48 prompts and compares new examples with replay from a shared optimizer state.

The [existing training workflow](docs/forecast.md) also accepts `--exploratory` for collection and training without a passing fixed-search screen. Exploratory records and checkpoints are excluded from confirmatory comparisons.

The [scaling dry run](docs/scaling.md) asks a prior question with no hosted model. It trains small readers from scratch to predict the next weight of public checkpoints, each against twins trained on scrambled copies, and measures how the gain moves with reader size, data and the way weights are written down. It runs on a CPU.

## Development and decision rules

Run the [frozen pilot](docs/pilot-design.md) in a deployed session. The repeat below changes the subject prompt format on fresh draws after a failed first screen. Keep the results separate.

```sh
wsp pilot --session eigenweight --seed 43127 --out runs/plain
wsp pilot --session eigenweight --seed 43128 --chat --out runs/chat
```

Require fixed search to beat both no change and matched random by at least three points, with a positive lower paired 90% bound for both contrasts. A small pilot cannot pass. Retain every request, invalid program and abstention. Before a private evaluation set the time limit to twice the development baseline's 95th percentile, including transfers and tool delays. Lock the same time, read, trial, decoding and token limits across compared arms. Measure complete interactive episodes for that calibration. One-call pilot timings cover a different workload.

### Confirmatory research run

These commands require a passing plain-format pilot. Use `--chat` on collection and evaluation for a passing chat-format design. Collection checksums four-request shards locally and resumes in the same directory. Plan for substantial disk and GPU use. The full bank contains 1,024 requests, 8,192 proposals and one keep alternative per request.

```sh
wsp collect --session eigenweight --pilot runs/plain/pilot.json --out runs/bank
wsp prepare --bank runs/bank
wsp train --bank runs/bank --pilot runs/plain/pilot.json \
    --probe runs/probe/probe.json --out runs/fit
```

Default research arms are `direct effects endpoints` and seeds are `0 1 2`. Each seed shares a warmed adapter. The controller packs independent datums into four 4,096-position budgets per optimizer step, with no attention across histories. It checks forecast coverage, paired token order and exposure. The defaults are 1,000 forecast and 250 supervised steps. Select stages with `--cpt`, `--warmup`, `--forecast` and `--sft`. Zero skips a stage. Use `--state` for a compatible Tinker training state. Re-run the same command and directory to continue from saved optimizer progress. Frozen state and sampler URIs are in `training.json`.

Tinker states default to a **24-hour lifetime**. Specify `--ttl SECONDS` consistently on the probe and fit. Check [checkpoint capacity](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/) before scaling. A complete sweep saves more than 100 states over its lifetime. Plan retention for intermediate states, common parents and final adapters before launching. Local progress files cannot reconstruct expired weights.

The post-trained Mini and Small and Mini Base use their native renderers. To opt into priced models, supply `--allow-paid --model thinkingmachines/Inkling-2-Small` or `--allow-paid --model thinkingmachines/Inkling-2-Mini-Base` consistently from pilot and probe through evaluation. The flag permits paid usage and does not impose a dollar cap.

### Evaluation and online learning

```sh
wsp evaluate --session eigenweight --subject-id qwen-dev --split dev \
    --training runs/fit/training.json --seconds "$SECONDS_LIMIT" --out runs/dev
wsp online --session eigenweight --state "$SELECTED_TRAINING_STATE" \
    --seconds "$SECONDS_LIMIT" --updates 100 --group-size 4 --out runs/online
```

Set the environment variables to the calibrated time limit and the development-selected pre-online training URI. For a single policy use `--sampler`, or omit both sampler and training report for the unadapted model. Controls include `--track task`, `--track static`, `--swap`, `--split ood` and `--finalist`. Test and replication panels require an independently locked `--power-plan` with matching subject fingerprints. Paired scores are in `scores.jsonl`.

Freeze all supervised arms before [online learning](docs/online.md). This comparison requires multi-step gains and failures on training rewards. Policy gradient and success-only imitation receive identical exploration trajectories. Both are evaluated on fresh requests. See [mechanism experiments](docs/mechanisms.md) for compensation, reversal, compact codes and transfer. The [OpenWSP adapter](docs/evaluation.md#openwsp-v8-practice) keeps external practice scoring separate from training.

## Costs and records

```sh
python -m wsp.accounting runs/probe/usage.jsonl runs/link/usage.jsonl \
    --bank-costs runs/link-bank/costs.jsonl --fit runs/link \
    --colab-seconds "$GPU_SECONDS" --units-hour "$CU_RATE"
```

Supply the allocation time and measured rate from Colab. Add `--usd-per-unit` to price GPU use. Without it the USD estimate is null. Token estimates apply the configured list rates, without cache discounts or storage. Summed call seconds can overlap. Use command wall time and GPU allocation time for elapsed costs. The training-hour projection requires 100 warmed updates of each phase.

Keep all credentials, checkpoints, downloaded subjects, test panels and output directories out of source control. See [subject and bank formats](docs/subject.md) for the audit records.

## License

Copyright © 2026 Kyle Kistner. All rights reserved. [Proprietary license](LICENSE). Commercial use requires a separate written agreement. Third-party models and software retain their own terms.
