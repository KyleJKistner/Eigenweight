# Local numerical evaluation after supervised training

This branch consumes [local reader fits](training.md) and a [separate subject worker](subject.md). It measures selection from a finite patch menu. A win supports ranking within that menu. Open-ended synthesis and the hosted text agent require their own evaluations.

Set the wall limit from `wsp.stats.time_limit` on baseline development timings including tools and transfers. Lock it for all arms. Model loading precedes the request timer. The timer includes retrieval, ranking, validation, practice generation and submission. Private evaluation time is reported separately.

## Disposable end-to-end check

Run these commands in a fresh working directory with the package installed.

```sh
python - <<'PY'
from wsp.bank import collect
from wsp.tasks import requests
from wsp.verifier import Verifier
with Verifier("tiny", batch_size=16, max_new_tokens=2) as model:
    collect(model, requests("train", per_task=1), "scratch/bank", small=True)
PY
python -m wsp.training --smoke --bank scratch/bank/bank.jsonl --out scratch/fit
python -m wsp.replay replay scratch/fit/seed-0/effects.frozen.pt scratch/replay.jsonl \
    --subject tiny --subject-id fixture --smoke --seconds 60 --seed 22
python -m wsp.replay live scratch/fit/seed-0/effects.frozen.pt scratch/live.jsonl \
    --subject tiny --subject-id fixture --smoke --seconds 60 --seed 22
python -m wsp.replay paired scratch/fit/training.json scratch/paired.jsonl \
    --subject tiny --subject-id fixture --smoke --seconds 60 --seed 22
```

The example limit is for a smoke test. The fixture is random and untrained. This run uses reduced private panels of 8/4/4 cases, one request per task and in-memory trials on the worker. Paired rows carry `split="smoke"` so a statistical analysis cannot silently include them in a full study. Output files are exclusive and must be new.

## What each run measures

Each decision ranks three actions, drawn by cycling the eight fixed intervention templates with offsets 0, 4 and 6 and independent deterministic draws. For each operation the reader requests a linked gate row, up row and down column. Unit selection and sign/strength are fixed in the menu. The reader predicts the result of each action and submits the maximum. This branch uses the direct head, trained in the three primary arms. An auxiliary-only fit without direct supervision needs a different policy.

- **Replay** freezes the first set of retrieved slices once, including the request, metadata, candidate programs and tool text. It scores the next action with correct, masked or cyclically reassigned numerical content. It checks equal text IDs, action IDs, slot counts, positions, roles and links. All three decisions precede private grading. Each treatment pays the same measured retrieval time. The signed scores, selected patches, prediction vectors and layout fingerprints are in `choices`. This test holds textual summaries fixed for a hybrid. It isolates the extra information carried by the numerical slots.
- **Live search** uses the same fixed practice panel for eight rounds. A turn includes the brief request, stock practice counts, up to two most recent practice reports and the new evidence. One candidate gets an execution per round. An invalid proposal consumes a trial. The policy keeps the earliest strictly positive practice improvement with zero regressions, or explicitly keeps stock. The one-trial decision freezes after round one. `choices.one` and `choices.full` are graded on the same hidden cases after both decisions are fixed. The grader reuses identical edited answers when decisions coincide.
- **Whole-vector comparison** runs two complete searches. Fit one reader with `token_width=256, whole=False` and another with `whole=True` and the full subject width. Use equal-width subjects, matched training data and measured cost. `compare_widths` checks exact read coordinates and hidden panel hashes. Report both outcomes and the `matched_reads` indicator. An interrupted run can fail this check.
- **Paired comparison** loads every direct, effects and endpoints checkpoint in a native training report. It checks the pre-online phase, arm, seed and run identity. Output includes score, checkpoint curriculum identity, warm-up hash, budget hash and trial evidence. The curriculum identity hashes the deterministic fit settings, ordered bank hash and seed. Keep the original fit directory, including the warm-up checkpoint.

The action menu uses a fixed read schedule. A learned score changes the actual trial, subsequent practice feedback and final submission. A retrieval-policy comparison that allows arbitrary tool programs answers a broader question. Every candidate forward, including every candidate's action tokens, counts against the 4,096-position turn. The selected program also counts against the 8,192-token output limit. All three pathways use the same bounded kernel and patch validator. A replay result with a timeout or invalid action retains its floor score.

```python
from wsp.replay import compare_widths
from wsp.training import load_reader
from wsp.tasks import requests
from wsp.verifier import Verifier

patch = load_reader(patch_checkpoint)
whole = load_reader(whole_checkpoint)
with Verifier(subject_path, max_new_tokens=8) as subject:
    result = compare_widths(subject, requests("dev")[0], patch, whole, seconds=locked_limit)
```

## Prospective primary comparison

Drop `--smoke` for the full schedule. Use `--subject` for the local safetensors directory and `--subject-id` for the roster ID. The optional device flags are `--reader-device` and `--subject-device`. Full paired evaluation requires three seeds, a 256-value hybrid, 32 balanced requests per subject, and cold reloading of each distinct valid submission. Keep the same draw seed across subjects in a split. Fit time and the one-time load are outside the per-request ceiling.

1. Run `paired` with `--split dev` for the development subjects. Combine the output JSONL files into the development rows for [sample locking](evaluation.md).
2. Freeze the sample plan using `python -m wsp.stats lock development.jsonl roster.json design.json`. Check training work, lineage independence and checkpoint provenance before unlocking private evaluation.
3. Run `paired` again with `--split test --plan design.json` for every registered test subject and a fresh request draw. An unregistered subject, changed sample lock or overlapping development requests fails the preflight.
4. Combine the test rows and run `python -m wsp.stats primary test.jsonl design.json`. Repeat with `--split replicate` and the separate registered family.

Model file and roster identifiers must refer to actual independent subjects. Fitting a fixture or changing a subject ID alone cannot establish that independence.
