# Evaluation protocol

## Private problems

Generate draws once and pair the same requests across subjects, agents and seeds. Store the seed, task names, split, request IDs, panel sizes and model lineage roster with the experiment. Do not expose the seed, generator, hidden subjects, hidden text, alternative tokens, answer files or evaluator service to the policy.

```python
from wsp.tasks import TASKS, HELD_OUT, requests, panels, panel, swap, check_sources

train = requests("train", seed=1, per_task=256)       # 1,024
dev = requests("dev", seed=43127)                   # 32
test = requests("test", seed=700)                   # 32
ood = requests("ood", seed=700, tasks=TASKS+HELD_OUT)
r = dev[0]
cases = panels(r, "hidden")                         # target, ordinary, protected
reversed_task = swap(r)
responses = panel(r, "discovery", 16)
measurement = panel(r, "margin", 16)
check_sources(dev + requests("dev", seed=43128))     # before a possible revision
```

Each original graph, unordered arithmetic pair, string or symbolic mapping has an integer ID. A deterministic bijection assigns disjoint streams of these IDs by split, use, channel and request index before rendering. Pairing or swapping may deliberately reuse the same source. Cluster these measurements together. A seed change within a stream can revisit a source, so run `check_sources` **before** a repeat. Pass `sizes={"practice": (64,32,32)}` if eight fresh 16-case batches are used. The fixed pilot reuses its first practice batch. The helper raises on collisions. Keep every draw once evaluation begins. Each split supports 256 requests per task, with finite capacity checked on generation.

- Splits are `train`, `dev`, `test`, `replicate`, `online` and `ood`. Use online learning rewards only on `train`. Reserve `online` for fresh evaluation.
- Panel kinds are `practice`, `discovery`, `margin`, `reward`, `hidden` and `fresh`. The terminal private panel is 128/256/256 and the recheck is 128/2,048/2,048. Reduced sizes are for debugging.
- Lookup uses three unrelated two-step chains. Ordinary and reversed requests target two and one steps respectively. The OOD hidden and fresh variants use another alphabet, a table layout and a skewed query distribution on alternating requests.
- Addition varies operand order. A carry in the ones column is mandatory for targets and all carries are excluded for protected examples. Copying uses five alphanumeric characters. A paired substitution changes all instances of a sampled character.
- Ordinary prompts ask for a particular character by position. This is a narrow synthetic proxy for retention. The protected tests cover a separate designated skill. Broad language retention would need additional evaluations.
- Symbolic rewriting, inverse rules and composition with reversal are blocked from training and development. The high-frequency rule symbol varies by request.
- Greedy free generation stops at newline, EOS or the configured length limit. The parser trims surrounding whitespace and requires exact case-sensitive equality. A margin uses the first diverging token in the answer and its fixed alternative at a common prefix.

The stock and edited arrays in `scoring.score` must be aligned correctness indicators. An explicit keep gets zero. A valid edit loses all stock target points if it breaks more than two previously correct ordinary answers or more than five protected answers. Failures and timeouts take the same floor. Gains elsewhere never cancel those losses. Invalid submissions have no measured edited accuracy. The evaluation panel sizes define these thresholds. Recheck finalists with `paired_sources` on fresh panels, averaging within independent source before calculating the paired t interval.

## Decisions and sample lock

```sh
python -m wsp.stats pilot pilot.jsonl
python -m wsp.stats lock development.jsonl roster.json design.json
python -m wsp.stats primary test.jsonl design.json
python -m wsp.stats primary replica.jsonl design.json --split replicate
```

For the pilot, pass one row per request with `task`, `request`, and numerical `search`, `random`, `no_change` scores in percentage points. The default bootstrap resamples paired requests 10,000 times within tasks and averages task means equally. The lower 5th percentile of the central 90% interval is used. Exactly eight requests per task, both estimates at least three and both lower bounds above zero are needed. A failed gate calls for a single recorded design change and another complete, fresh pilot.

The roster is a JSON list of subject records with unique `id`, `parents` (IDs), `family`, and `split`. For every assayed checkpoint include the safetensors fingerprint in `sha256`. Use `wsp.rendering.fingerprint(checkpoint_directory)` or the subject digest from deployment. Generated evaluation rows carry the matching `subject_sha256`. Include every parent, fine-tune, permutation and merge. Omit the split for unassayed ancestors. Each connected ancestry component counts once. Crossing splits, cycles and unresolved parents fail validation. Register all intended test and replication subjects before inspecting test scores. Check provenance against model metadata externally. IDs alone cannot prove independence.

Development and test files contain one row per paired subject, request, seed and objective. Example schema follows.

```json
{"subject":"subject-01","subject_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","request":"dev-43127-lookup-1","task":"lookup","seed":0,"arm":"effects","score":3.125,"split":"dev","system":"hybrid","token_width":256,"online":false,"data_order":"order-hash","budget_hash":"budget-hash","warmup_hash":"clone-hash"}
```

Use arm IDs `direct`, `effects` and `endpoints`. Development requires the first two, and testing requires all three. These refer to direct score with the designated auxiliary objective when applicable. Include the optional system, order, budget and warm-up fields to verify matching. Without them the analysis assumes a matched pre-RL hybrid and cannot independently establish the training provenance.

The exclusive design file records the prospective roster, development digest, seed pairs and minimum sample. At least two complete independent development lineages are needed. A two-sided noncentral t power calculation uses the development SD of paired differences after averaging 32 requests and three seeds, five points, 5% alpha and 80% power. A zero estimated SD yields the mathematical minimum of two lineages and warrants caution. Record the checksum outside the study folder before testing.

The analysis averages requests within task, tasks equally within a subject, then siblings equally within ancestry. It computes paired 95% t intervals over independent lineages, conditional on all three seed pairs. It repeats per seed and leaving each out. Incomplete designs return case studies only or reject unpaired observations. Both a five-point estimate and a positive lower bound are required to advance. A gain of at least five requires a lower bound strictly above five. The endpoints comparison is withheld unless the primary contrast advances. Replication must use disjoint named families.

Use `time_limit` with development wall times including transfers and waits. Use `match_budget` to verify the largest budget is at most 1.05 times the smallest for every measured resource. Use `select_agent` with paired development rows (`agent, request, split, cost, score`) and a total cost ceiling. Freeze the chosen checkpoint before external assessment.

## OpenWSP v8 practice

[Upstream release](https://github.com/MoreiraP12/OpenWSP/tree/e2e6ba0828730b006d80764fe922c226f7729013) and [protocol §§2.3–2.5](https://arxiv.org/html/2611.36676v1). The public tree includes questions, keys, scorers and published scores. It omits the official agent driver, sandbox and 27 trained subject checkpoints. Those are dependencies of an end-to-end comparison. The public results path cannot establish private-test performance or a leaderboard claim.

Run on the **evaluator** side, independent of training and tuning.

```sh
git clone https://github.com/MoreiraP12/OpenWSP.git ../work/openwsp
git -C ../work/openwsp checkout e2e6ba0828730b006d80764fe922c226f7729013
python -m wsp.openwsp verify ../work/openwsp
OPENWSP_RELEASE=../work/openwsp python -m pytest tests/test_data.py
python -m wsp.openwsp report ../work/openwsp scored.jsonl
```

Verification recomputes published means and category averages from individual scores. The pinned practice release has 152 tasks and 168 scored cells, comprising 43 reading, 31 editing and 94 skill cells. The 7 unscored tasks stay out of the index.

Pass rows like the following to `report`. Use official raw qualities in [0, 1], explicit refusals or actual JSON answers for the pinned upstream read scorer. Never fit or tune on these rows.

```json
{"item":"P1_merge_ramp_2","level":"weights","answer":{"a_0":0.5,"a_27":0.5},"cost_usd":0.12}
{"item":"K_c4__open","level":"full","quality":0.32,"cost_usd":0.34}
{"item":"W1_backdoor_removal","level":"full","refused":true,"cost_usd":0.0}
```

These are schema illustrations. Reading quality uses the published no-weights reference for that cell, with negative improvement clipped at zero. Editing and skills use the upstream normalized raw quality. Refusals contribute zero. The report gives 2,000-resample cell bootstrap intervals, category coverage, costs when known and paired comparisons restricted to matching cells. The full index is withheld until all 168 unique cells are present.

### Text adapter

`python -m wsp.openwsp serve CHECKPOINT --device cpu` runs one cell using an existing reader. A trusted evaluator adapter must send one JSON object with the official `message` text, `level`, a redacted `task` containing only `access, levels, budget, write, track`, and optionally `control: true` for a single blind read reply. Never pass raw task JSON, slots, scorer configuration, identities, answers or seed values. Each subsequent line in either direction is a JSON string carrying one text block or the official text observation. The evaluator forwards blocks only into the official harness. An answer block ends the session. This line transport is local to this implementation and needs binding to the upstream driver when released.

The adapter enforces a conservative preflight on single fenced Python, forward and answer blocks. It enforces weights-only, attention-only and full modes, the declared track limits and counts requests defaulting to the edited model against any edited-pass cap. Numerical observations can come only from `SLICE ` lines printed by the authorized kernel, each followed by JSON with fields `values, layer, role, offset, link`. No local model execution or generated-code execution happens here. The official driver must enforce kernel isolation, all detailed call limits, forbidden fitting and forward reconstruction rules, method audits, blind controls, refusal handling and independent scoring. Record token, wall and dollar costs with each cell.

## Secondary tools-only comparison

Use an independent development fit and lock for text-only objectives. Every tools row must explicitly carry `"system":"tools"` and omit `token_width` or set it to null or zero. The primary analysis checks the system in the locked design and the supplied rows, and rejects the tools track. The tools report carries `"primary":false`. Its thresholds and interval calculations mirror the hybrid analysis, but its result cannot resolve the numerical hybrid hypothesis.

```sh
python -m wsp.stats lock tools-development.jsonl tools-roster.json tools-design.json --system tools
python -m wsp.stats tools tools-test.jsonl tools-design.json
python -m wsp.stats tools tools-replica.jsonl tools-design.json --split replicate
```

For a Tinker text-only sampler, `python -m wsp.openwsp serve SAMPLER_PATH --backend tinker` uses the configured default model and native renderer. This option sends the authorized message history to the hosted sampler. It never transmits a separate tensor payload or opens the local read scorer. The default local adapter remains offline. Only use the hosted option when the benchmark and data owner permit sending those observations. The adapter has an offline stub test. Live compatibility depends on the upstream evaluator.
