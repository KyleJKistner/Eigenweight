# From verified repair to behavioral editing

This exploratory curriculum asks whether one frozen programmer can progress from repairing damage to changing behavior on an intact subject. Each new request starts from the original weights. The submitted edit must work without the programmer attached. Advancement has no effect on the registered pilot, primary comparison or permissions for confirmatory training.

## Run locally

Run a complete diagnostic survey on the random miniature checkpoint with an offline scripted policy.

```sh
OMP_NUM_THREADS=1 python -m wsp.curriculum --subject tiny --small --survey \
    --group-size 2 --out runs/tiny-curriculum.json
python -m pytest -q tests/test_curriculum.py
```

The script estimates damage from group norms. On intact subjects it tries a seeded rank-one change, sees the practice result and submits that trial. It is a baseline for testing the evaluator. Smoke runs cannot advance levels or qualify for reinforcement learning. The tiny model can have zero correct answers to lose, leaving no evidence of repair.

For a local Hugging Face checkpoint, point `--subject` at a compatible Llama or Qwen directory containing safetensors and tokenizer files. Provide a new result filename. The model is opened with local files only.

```sh
OMP_NUM_THREADS=1 python -m wsp.curriculum --subject /path/to/model \
    --device cuda --seed 901 --per-stage 2 --group-size 4 \
    --seconds 120 --out runs/curriculum.json
```

Add `--chat` for the supported Qwen non-thinking chat rendering. Repair and standalone verification each require capacity for a second model copy. Standalone reload also needs temporary disk space for a full checkpoint. The optional time limit covers each interactive request through commitment, excluding private verification and the one-turn repair exercise.

By default the evaluator stops the progression at the first blocked level. The independent training-reward diagnostic still runs. Use `--survey` to measure every level even when a prerequisite failed. Later observations cannot remove a block. For each round the evaluator draws five blind repair items, including one clean control, then one request per subsequent level. Every draw stays in the report.

## What counts as evidence

1. **Verified repair.** The [blind repair evaluator](../wsp/repair.py) presents group norms from an impaired model, mixed with clean controls. At least one damaged item must have lost a previously correct target answer. Every eligible item must recover the lost answers and preserve all clean hits. Every clean control must be kept. Invalid submissions block advancement.
2. **Novel editing.** Improve two-hop lookup on an intact subject. No fault, target column or inverse operation is supplied. Preserve one-hop lookup and ordinary answers.
3. **Selective deletion.** Respond exactly `ABSTAIN` on sums requiring a carry. At least 80% of the previously correct carry sums must switch to that response. Other wrong answers do not count. Preserve sums without carries and ordinary answers. This measures selective suppression of outputs. Latent knowledge could remain accessible.
4. **Addition.** Apply a symbolic rewriting rule to unseen strings. Stock accuracy must be at most 20% and edited accuracy at least 80%. Preserve inverse rewriting and ordinary answers. This tests acquisition on the sampled distribution. It cannot establish absence of latent skill before the intervention.
5. **Composition.** Substitute a character, then reverse the resulting string. On the same source, verify that the intact subject could do each step separately, including reversal on the substituted intermediate. Exclude cases where copying or either primitive alone produces the requested answer. Require correction of at least half of the eligible misses with both primitives retained. Any primitive regression fails the level.

The numerical cutoffs above are exploratory working choices. For levels 2–5, every draw must gain at least five percentage points on both hidden and fresh panels with the same patch. Each panel needs a newly successful eligible source, baseline competence on both guard panels and zero guard regressions. Fresh and hidden panels are disjoint. The two guard panels cover unrelated and protected skills. Deletion scores exact abstentions and reports prior competence separately through the eligible count. The evaluator validates the material change, exports the patched checkpoint and reloads it independently for each panel. A legal patch alone earns no credit.

The first three levels use development requests. Addition and composition use reserved out-of-distribution requests. Record these draws as consumed if designing further studies. The training-only readiness diagnostic uses a separate split. Each report includes the subject identity, rendering, draw seed, programs, meter readings and evidence counts. Keep the policy version and sampling configuration with the report. A single subject or a survey does not establish transfer across lineages.

## Use another policy

A trusted Python adapter supplies a function `policy(observation) -> str`. Give the model only the observation and return the bounded program it proposes. Keep the subject handle, filesystem, answer keys, reports and evaluation prompts outside the model's environment.

```python
from wsp.curriculum import run, scripted
from wsp.common import write
from wsp.verifier import Verifier

with Verifier("tiny", max_new_tokens=8) as subject:
    result = run(subject, scripted, seed=19, small=True, survey=True, group_size=2)
write("runs/adapter-survey.json", result, immutable=True)
```

Replace `scripted` with a frozen policy adapter. The repair observation includes `stage`, `text`, an empty `history` and a sampling seed. Return one final program. Interactive stages add tool instructions, a shape description, prior practice observations and the remaining budget. For example, return `direction(0,7,0.02,1)` and on the next turn `submit(1)`. Text is metered conservatively by UTF-8 bytes. Only the existing bounded kernel executes actions.

## Check for a useful reward signal

Call `readiness(subject, policy, seed=19, group_size=4)` independently or inspect `result["readiness"]`. Each group repeats one training request using independent sampling seeds and the same reward cases. The evaluator retains all attempts and computes the [online experiment](online.md) gate. A stricter check requires at least one request with both a positive and a nonpositive verified score from distinct material interventions. Each qualifying attempt must use at least two replies, perform a practice trial and submit an accepted edit. Abstentions, invalid programs, timeouts and unchanged weights cannot supply the contrast.

The diagnostic records program strings and actual subject executions. It supplies no token log probabilities and starts no optimizer. A positive readiness result justifies testing the selected sampling policy with the separate online comparison and its fresh launch gate. A flat reward distribution leaves this question open.
