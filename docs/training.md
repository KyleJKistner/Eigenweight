# Local numerical reader

This is a separate research path for learning directly from tensor slices. The [Tinker forecasting implementation](forecast.md) uses text evidence and vocabulary probes.

## Quick verification

```sh
python -m wsp.training --bank bank.jsonl --out run --smoke
python -m pytest tests/test_reader.py
```

Smoke mode uses a frozen, randomly initialized recurrent transformer to exercise every stage of the three-arm fit on CPU. It provides no evidence of programming ability. Use a fresh output directory when changing data or hyperparameters.

Rows are JSON objects with `request_id`, `text`, `action`, `accepted`, `score`, `endpoints`, optional `coefficient`, and `slices`. Each slice contains `values`, `role`, `layer`, `offset` and a temporary `link` shared across the unit's gate, up and output pieces. Include only observations made before proposing the action. Mark verified demonstrations, including revisions and decisions to keep, with `accepted`. See [forecasting](forecast.md) for label conventions. All attempted edits enter intermediate training.

The reader uses the same target and protected channel means as hosted training for collected banks. The first two margin slots carry these means and any remaining slots are masked. Keep `design.json` beside an older `bank.jsonl` for nonstandard panel sizes.

Use `python -m wsp.training --exploratory --bank runs/exploratory/bank.jsonl --config config.json --out runs/local-fit` to train an exploratory bank with any supported backbone, seed count and schedule. The Python equivalent is `fit(training_rows, "runs/local-fit", cfg, exploratory=True)`. An exploratory bank also works with the short `--smoke` check. The training report and frozen adapters carry the exploratory marker. Their checkpoint phase excludes them from the paired confirmatory evaluator.

```python
from wsp.training import TrainConfig, fit, load_reader

cfg = TrainConfig(backbone="Qwen/Qwen3-0.6B", device="cuda", system="hybrid", pack=True)
report = fit(training_rows, "run", cfg)
reader = load_reader(report["checkpoints"]["effects"]["0"], device="cuda")
predictions = reader.predict(unlabeled_candidates, replay="correct")
action = reader.generate(prompt_row, max_new_tokens=128)
```

Pass `--config config.json` with equivalent TrainConfig fields for command-line runs. Full schedules default to 1,000 intermediate and 250 supervised steps with four gradient-accumulation units per update. Enable `pack` to fill each unit up to 4,096 positions, using independent forwards to isolate histories. Training reports observed positions and timing. Exact data order, context and heads match across the primary arms. Re-running the same configuration resumes the latest atomic stage checkpoint. Each seed shares one warmed state. Frozen pre-online adapters are saved separately from optimizer checkpoints. Keep the original backbone, tokenizer and revision available for reloading.

## Architectures and ablations

- The numerical and hybrid systems normalize signed patches and supply position, length, layer, role, zero-vector and log-scale features. Use `whole=True` and set `token_width` to the subject's full vector width for the whole-vector control. Provide complete equal-width vectors.
- The tools system converts selected vectors into textual summaries. The caller determines whether text includes tool responses. Supply those only to tools and hybrid agents. A shared interpreter must validate every proposed action before execution.
- Compare `correct`, `masked` and `reassigned` replays on identical candidate lists. The latter moves payloads cyclically within valid-length groups and rotates coordinates for singleton groups. An invariant or single-value vector can remain unchanged.
- Primary arm names are `direct`, `effects` and `endpoints`. Both auxiliary arms include direct supervision. Secondary names are `effects_only`, `masked`, `next`, `mixture` and `skip`. Secondary objectives without direct supervision require evaluating generated actions. The direct ranking head may be untrained there.
- The retention probes are eight fixed two-choice likelihood comparisons. Supply a larger disjoint probe suite through `fit(..., probes=...)` before interpreting retention.

The [TML-d24 model card](https://huggingface.co/thinkingmachines/TML-d24-varloop-research/blob/main/README.md) describes variable depth and mixed-precision experts. The loader targets [Transformers 5.27.1's Inkling2Loop](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py), with adapters on the query and value linear projections inside each repeated layer. A compatible native modelopt runtime and a differentiable path through those expert kernels must be verified on the selected accelerator. No local TML hardware qualification is asserted. The [Qwen3 fallback](https://huggingface.co/Qwen/Qwen3-0.6B) uses its native fixed depth. Optional `quantization="nf4"` requires CUDA and bitsandbytes for the fallback.

`compare_passes` reads rows labeled `train` and `dev`. It checks identical weights at three and five passes, then retrains copies with a matched active-parameter-token estimate and reports elapsed time. The estimate uses 5.4B and 7.4B active parameters as stated on the TML card. It is a compute proxy.

`online_compare` accepts a development-selected frozen checkpoint and callbacks for fresh training rollouts and test evaluation. Step −1 gates launch on both positive and nonpositive scores in a multi-step pilot. Each rollout returns a training request ID, split, score, subject execution count and turns. Record a bounded selection as `{"candidates": rows, "index": chosen, "temperature": 1.0}` using `reader.sample`. For generated actions record the exact sampled token IDs and temperature. Success imitation uses zero loss on failed trajectories. The report flags unequal subject executions or training token and attention counts outside five percent. Exclude mismatched comparisons from conclusions.
