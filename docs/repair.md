# Blind repair curriculum

This one-turn exercise asks a programmer to restore copying behavior after a controlled impairment. It uses the same bounded patch interpreter and the same relative-norm limit as the broader study. It asks a narrower question than improving an intact network. The learner knows the possible multipliers and receives four candidate groups per table. Correctly identifying a damaged group from current norms can suffice.

## How blindness works

The trusted evaluator retains an intact subject and loads a separate working model from the same local checkpoint, dtype, batch size and generation settings. With `ChatSubject`, both models receive the same non-thinking chat rendering.

For each split the evaluator measures outgoing MLP activity on 16 discovery copy prompts. It ranks contiguous groups by activation magnitude times outgoing-column norm. Groups have 16, 8, 4, 2 or 1 columns. The constructor looks for at least four feasible equal-size groups per layer and reserves some slack below the norm limit. Alternating blocks of 16 columns separate training and development locations. The two splits have disjoint prompt sources as well.

The evaluator installs a legal impairment on the working model. Inside this context a student's patch starts from the **damaged weights**. Every tensor operation sees only that model. A change that would pass against the original model can fail the 5% limit against its damaged copy. Both the damage and any proposed repair use the standard validator. The evaluator restores stock weights in a cleanup block even if a trial fails.

The student sees a shuffled table of current group norms and coordinates, with the possible repair factors. The student never sees intact norms, deltas, generation histories, discovery activations, answers, damage labels or the reference action. The controller uses opaque IDs to reunite actions with requests. Preserve the complete sample set for each comparison and provide only the `text` field to the student. Model selection must use a separate split if this development cohort is used for a final report.

| Level | Intervention on the working model | Teacher procedure |
| --- | --- | --- |
| `attenuation` | Multiply a selected group by 0.25 | Multiply by 4 |
| `amplification` | Multiply a selected group by 2 | Multiply by 0.5 |
| `composition` | Attenuate one group in each of two different layers | Combine two corrections |
| `mixed` | Cycle through the three levels | Use the corresponding procedure |

Every fifth draw is an intact control with the same table format. The inverse transformation generates a proposed teacher program. Whether a program qualifies for imitation depends on free generation after the repair. A deleted column cannot be recovered through multiplication alone. Probe deletion, redirection and additive edits separately using the [mechanisms suite](mechanisms.md).

## Verification and interpretation

Every draw is retained. Training uses reward prompts. Development uses hidden prompts. Both use independent copying targets, ordinary character-position cases and protected substitution cases. Defaults are 64 target, 16 ordinary and 16 protected cases. Specify `cases=128, controls=256` for the larger private panel sizes. The smaller exercise cannot substitute for the primary study.

- A **lost** target was correct before the impairment and wrong afterward. A **recovered** target is one of those same cases answered correctly after the edit. A new correct answer elsewhere cannot substitute for it.
- A **verified repair** requires a valid edit, at least one recovery, no lost intact answers across any panel after repair, and acceptance under the standard preservation check relative to the damaged model. This is a restoration criterion. Signed gain from the damaged checkpoint is also reported and can differ if the impairment happened to improve another answer.
- A **clean keep** requires an intentionally intact draw and a decision to keep the checkpoint. The SFT rows include verified repairs and clean keeps only. Failed attempts, invalid programs and damage that changed no previously correct target remain in the attempt logs. An empty accepted set should stop training.
- The aggregate recovery rate pools recovered and lost target counts. It is undefined when no target was lost. Report the number of eligible draws as well. The standard decision score uses the damaged checkpoint as baseline. It assigns invalid edits the usual negative stock score.
- The meter covers the one-turn exercise and tensor reads. The caller separately records actual model token usage, transfer time and sampling cost. The exercise uses deterministic greedy in-memory model evaluation on the trusted host. The primary study's independent checkpoint export and expanded preservation checks remain separate obligations.

## Controller API

```python
from wsp.repair import Repair, norm_baseline
from wsp.rendering import ChatSubject
from wsp.verifier import Verifier

with Verifier(checkpoint_path, device="cuda", batch_size=64, max_new_tokens=8) as worker:
    task = Repair(ChatSubject(worker), seed=731, cases=64, controls=16)
    train = task.collect(count=16)
    rows = train["rows"]      # text, action, request_id, accepted, split
    blind = task.prompts(count=8)
    fixed_actions = norm_baseline(blind)
    fixed_result = task.evaluate(fixed_actions)
```

For Colab, keep one matching service configuration for `repair_collect`, `repair_prompts` and `repair_evaluate`. Use the same draw count for all development comparisons. Set the rendering to chat before creating the repair task. Pass the same configuration on subsequent calls so the service retains the blinded cohort.

On the programmer host, `wsp.stages.ce_batch(fmt, rows, "sft")` adds the tool contract to the student text and applies the native supervised mask. For sampling, use `fmt.prompt(TOOLS + "\n" + item["text"])` with `TOOLS` from `wsp.environment`. Send one object containing `id` and `action` per development item to `evaluate`. The fixed baseline uses the same rounded public tables. It corrects the smallest group below half the table median or the largest above 1.5 times that median and otherwise keeps the model. Compare against it and explicit keep before attributing improvement to learned reasoning.

```sh
python -m pytest -q tests/test_repair.py
```
