# Subject, verifier and intervention bank

## Running a check

The following exercises a disposable, randomly initialized three-layer Qwen3 with a byte tokenizer. It tests the machinery. Its scores carry no evidence about trained models. Run from the package root in an environment with the project dependencies installed.

```python
from tempfile import TemporaryDirectory
from pathlib import Path
from wsp.bank import collect
from wsp.interface import scale
from wsp.tasks import requests, panel
from wsp.verifier import Verifier

r = requests("train", per_task=1)[0]
with TemporaryDirectory() as d, Verifier("tiny", batch_size=16, max_new_tokens=3) as subject:
    a = scale(0, [7], 0.)
    chosen = subject.discover(panel(r, "discovery", 4), a, 2, k=1)
    b = scale(2, chosen, 0.)
    held = panel(r, "margin", 4)
    print(subject.validate(a + b))
    print(subject.paired(held, a, b))
    assert subject.generate(held, a) == subject.reload_generate(held, a)
    subject.save(Path(d) / "standalone", a)
    data = collect(subject, [r], Path(d) / "smoke", small=True, subject_id="tiny-seed0")
    assert len(data) == 9
```

For a trained subject, give `Verifier` a local Hugging Face checkpoint directory containing configuration, tokenizer and safetensors. The implementation uses stock Transformers causal language models with Qwen/Llama-style linear projections and a `logits_to_keep` argument. Only Qwen3 and the tiny Qwen3 fixture were exercised here. It never enables remote model code. Specify device, dtype, batch size and generation length once, then keep them fixed across arms. The defaults select FP32 on CPU and FP16 on accelerators. The pilot uses eight tokens. The generic runtime defaults to sixteen.

### Isolation and decoding

The trusted driver owns the verifier. Its worker is a fresh Python process reached over private JSON pipes. The RPC list is fixed. Use the metered store and bounded action interpreter as the policy interface. The worker has privileged model access and must stay unreachable by generated code. Process separation here assumes a trusted driver, tokenizer, model implementation and host. This is unsuitable for arbitrary untrusted Python execution.

A trial validates all matrices before modifying a parameter. The worker copies only touched weights, installs their validated replacements and restores the stock weights in a `finally` block. Nested trials fail. Gradients, dropout and parameter updates are disabled. `generate` runs the restored model with a transient patch. `reload_generate` additionally writes an independent safetensors checkpoint, reloads its tokenizer and model, and generates without any intervention hooks. Allow memory for both model copies and scratch disk for the checkpoint during this stricter check. Use `save` to retain a checkpoint in an empty destination.

Decoding uses the plain completion prompt, greedy next-token selection, left padding, explicit position IDs and cached attention. The first line stops at EOS, padding, a line break or the locked token cap. The scorer strips surrounding whitespace and requires an exact answer. The margin calculation tokenizes the prompt and both continuations separately, appends EOS to each continuation, and compares the logits of the first diverging tokens after their common prefix. It never constrains free generation.

## Patch contract

A patch is a JSON list. `[]` explicitly keeps the checkpoint. Matrix names follow the Hugging Face layout, for example `model.layers.9.mlp.down_proj.weight`. The whitelist covers MLP gate, up and down projections and attention Q, K, V and output projections. `shapes()` returns dimensions ordered as output by input. Every operation supplies a matrix `name` and an `op`.

| Operation | Other fields | Meaning |
| --- | --- | --- |
| `scale` | `columns`, `factor` | Multiply the selected columns of the current matrix. A zero on an MLP down-projection column deletes that unit's contribution. |
| `columns` | `columns`, `delta` | Add a literal array with shape output width by selected count. |
| `rank` | `left`, `right`, optional `alpha` | Add the product of two factors, with shared dimension 1–4, times the scalar. |
| `direction` | `seed`, `strength`, optional `rank` | Draw two Gaussian factors from a local CPU generator. Scale their product by signed strength times the stock Frobenius norm divided by the product norm. |

Operations compose in order on each matrix. Indices are zero-based. A column list holds 1–32 distinct indices. Shapes, field names, bounds, finite values and names are checked before use. The validator limits the entire submission to four matrices. On each matrix the installed weights must stay within 5% of its stock Frobenius norm. A requested deletion can violate this threshold even for an otherwise legal group size. Those failed actions stay in the dataset.

The column limit counts actually changed columns after casting the checkpoint. The alternate rank limit is applied to the complete arithmetic update before storage rounding. A sum of rank bounds at most four certifies it directly. Otherwise an SVD checks the joint numerical rank when more than 32 columns changed. This convention matters because elementwise FP16 or FP32 rounding can make a stored difference full rank. The norm check always uses the installed weights. `materialize` captures stored column deltas or the effective source factors and coefficient for low-rank edits. Transfer revalidates these numerical changes on the recipient.

`permutation(layer, seed)` gives an ordering with new unit i equal to old unit p[i]. A standalone checkpoint saved with `permutations={layer: p}` moves gate and up rows and down columns jointly. The intervention uses the original coordinates before relabeling. A later edit addressing old unit j on that derivative must address `p.index(j)`. Keep related checkpoints in the same lineage.

## Paired interventions

A and B are each one zero-factor down projection operation with A earlier than B. Discovery ranks later units by mean absolute activation change at the fixed margin prefix times the norm of their outgoing column. Measure on fresh prompts. The paired result includes intact, A-only, B-only, joint and clamped margins in keys `m, a, b, j, c`, plus `rescue`. With `answers=True` it also returns independently generated continuations for every arm.

Clamping runs an intact reference and an intervention in parallel at identical prefixes. Only the intervention proposes the next token, fed back to both streams. It drops A and substitutes intact B activations before the linear output projection at every position. Rescue instead substitutes the difference between the B activations after A fails and their intact value. By linearity this equals deleting both groups and adding only the change in B's output. Tests check it independently by installing both weight deletions and injecting the delta after the projection. The `failure` and `joint` modes of `generate_response` isolate diagnostic lesions on an already edited subject. These diagnostic hooks never enter a submitted checkpoint.

## Freezing a bank

`collect(subject, requests, out, small=False, subject_id=...)` requires unique canonical training requests. Pass a pinned, content-based checkpoint identifier for each subject. The design also records the runtime configuration, shape map, request order and panel sizes. A changed model under the same path and identifier would defeat provenance tracking.

Each request yields four stratified random proposals, four guided proposals and one explicit keep alternative. Random groups use sizes 1, 8, 16 and 32. Guidance uses a norm scan, signed low-rank trials on discovery prompts, a responding later group and a two-layer composition. When the largest scanned column violates the norm budget, its failure remains and the paired probe tries the lightest scanned unit. The fixed sampler uses the practice record for the final choice while retaining all eight attempts for regression. The practice winner must improve with no guard-panel losses. The bank records only already observed practice results in each prefix.

| File | Contents |
| --- | --- |
| `design.json` | Locked settings and ordered draws |
| `bank.jsonl` | Pre-action evidence, linked tensors, action, source and probability, direct score, auxiliary endpoints and imitation eligibility |
| `evaluation.jsonl` | Independent scores, generated answers, audits, failures, discovery traces and matched controls |
| `costs.jsonl` | Request wall time, phase calls, case counts, practice costs and exact retrieval coordinates |
| `manifest.json` | Digests of the design and three aggregate files, row counts and accepted count |
| `requests/` | Atomic, checksummed per-request shards for interruption recovery |

Reward labels use 128 target, 256 ordinary and 256 protected cases. Practice uses 8/4/4. Discovery uses 16 target cases. Auxiliary labels use eight different target and four protected cases, in that order. The direct label includes failed trials at negative stock accuracy. A failed action has no fabricated margin target. Ordinary labels are ordered intact then edited. Paired labels are ordered intact, A, B, joint, clamp. A positive verified score marks an edit eligible for imitation. Keep is eligible when practice selected it. The separate matched controls use the same layer, size, operation and a nearest-norm random group among twelve draws, or a new direction seed with the same signed strength.

Small mode reduces reward to 8/4/4, discovery to two and margins to two target and two protected cases. It omits matched controls unless `controls=True`. Only full panels support the specified acceptance decision. The scripted sampler estimates text positions using UTF-8 bytes and counts 256-value slots. Those costs describe offline collection. The live policy must use its own tokenizer and wall clock for a budgeted evaluation.

To resume, call `collect` with identical settings and the same destination. Completed requests are reused and the frozen aggregates are verified. Use a new location for changed settings. The full procedure returns the rows in memory, so provision space for the numerical arrays and the shards as well as the final files.
