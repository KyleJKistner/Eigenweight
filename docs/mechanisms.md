# Mechanism experiments

These are secondary diagnostics on fresh, held-out subjects after the paired objective comparison. Pre-register subject ancestry, requests, seeds, time limits, model revisions and the probe version. Use the same decoding rule in every condition. Keep every draw, including invalid patches, uninformative prompts and subjects with no demonstrable compensation.

The Python API accepts a trusted callback `policy(instruction, store)` that returns a JSON patch. The callback supplies text and approved weight observations to the frozen agent, charges its metered calls and runs the returned action through the bounded kernel. Never hand the Store, subject, verifier or hidden cases to untrusted code. In the examples below, `train_subjects`, `source` and `target` are independently loaded verifier clients. The target lineage must be absent from training. Use separate held-out request draws for different studies.

```python
from dataclasses import asdict
from wsp.common import write
from wsp.tasks import requests
from wsp.mechanisms import teach, Decoder, operations, recovery, transfer

for r in requests("ood", seed=802):
    write(f"results/{r.id}-ops.json", operations(target, r, policy))
for r in requests("ood", seed=803):
    write(f"results/{r.id}-recovery.json", recovery(target, r, policy))

train = requests("train", seed=810, per_task=8)
rows = [row for model in train_subjects for row in teach(model, train)]
decoder = Decoder.fit(rows)
write("results/decoder.json", asdict(decoder), immutable=True)
for r in requests("replicate", seed=820):
    write(f"results/{r.id}-transfer.json", transfer(source, target, r, policy, decoder))
```

## Operation probes

Five independent requests specify deletion, restoration of a half-strength column, seeded rank-one addition, redirection, and a composition across layers. Restoration exposes the damaged column on every metered fetch and scores the composed intervention from a clean original. To redirect a fraction `f` of the source unit's activity along another output direction, `redirect(layer,src,dst,f)` reads both original output columns. It replaces the source column with `(1−f)W_src + f W_dst` and keeps the destination unchanged.

Each action is compared with a reference edit on held-out prompts. Inspect the number of changed answers, matches among those changed answers, overall agreement, margin RMSE and preservation counts separately. If the teacher never changes an answer, matching all of its outputs provides no evidence of a behavioral change. The probe tests execution of specified edits. Selecting effective interventions from a behavioral request is a separate challenge.

## Causal necessity and rescue

Two early single-unit deletions A and P are sampled before seeing hidden prompts. The evaluator ranks candidate later units on disjoint discovery cases by activity change weighted by outgoing norm. For each failure it uses the first legal response group among the top eight with a legal matched control. The control is the closest in norm among 12 same-layer random draws that exclude the chosen respondent. A random match might itself participate in compensation. Retain that result.

On each hidden example the measured conditions are intact, A deleted, B deleted, joint deletion, clamp and rescue. In the clamp arm, A is absent and B is held at its intact value on the same prefix. In rescue, B contributes only the output difference between failure and intact streams after joint deletion. The two streams share generated prefixes. Each condition starts from the original subject. The report records the mean logit effects and the independent prompt sources satisfying all four exact-answer checks.

1. The intact model and the model with A removed are both correct.
2. Clamping B during the failure loses the answer.
3. Joint deletion loses the answer.
4. The difference alone restores the answer.

Use `probes.A.late` and `probes.A.control`, and the corresponding P records. Counts of successful rescues are conditional on the same prompts passing the earlier checks. Report the denominators. A clamp effect alone supports necessity under that intervention and does not establish sufficiency.

For the instruction reversal, both patches are committed before scoring. A case is eligible if both failures show intact correctness, correctness after failure and loss under clamp. After editing, the base answer must remain correct, the requested failure must lose its answer, and the protected failure must still recover in a clamp-sensitive way. Both preservation panels must pass. The report requires distinct materialized edits and success in both directions on the same prompt for `forward_and_reverse`. Compare the assigned, swapped and fixed-policy outcomes. The fixed choice deletes the first respondent for both instructions. Zero opportunities produce a null rate.

## Compact codes and algorithm transfer

The compact baseline samples 32 evenly spaced MLP output columns at each of three depths before reading the request. It stores the largest eight trace-normalized Gram eigenvalues and four column-norm summaries per depth. A fresh ridge decoder receives the 36 values and a task indicator with interactions. It predicts the scores of a finite menu comprising keep and the eight fixed procedures. Its training targets come from executing each action on training rewards only. Use multiple independent training subjects to identify between-subject variation. The fingerprint check rejects exact reuse of a training code. The lineage registry is still needed for related descendants.

Compare this decoder with its mean-code ablation, the full policy rerun on the target and the literal source update on the target. A source scale becomes an absolute column delta. A direction becomes rank factors in the source model's original scale before destination rounding. No destination renormalization is allowed. A geometry mismatch or illegal delta is recorded at the failure floor. Use compatible architectures and report those failures separately. The full agent has a larger action space than this small decoder. A weak result cannot rule out alternative reusable coordinates.

All scores use the same hidden cases and private preservation rule. Average paired results over independent lineages. Use the registered request and cost limits. Compact-code acquisition, decoder labeling, policy runs and diagnostic interventions are separate costs.
