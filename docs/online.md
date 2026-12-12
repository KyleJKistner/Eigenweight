# Online policy gradient and successful imitation

Run this experiment after the primary comparison. Select one frozen parent on development data before inspecting any online test. Both branches start with its weights and fresh optimizer state. Keep the pre-online checkpoint immutable.

```python
from wsp.online import online_compare

result = online_compare(
    selected["state"], environment, backend, "runs/online",
    updates=100, seed=17, group_size=4, seconds=development_time_limit,
)
```

The sample size and seed above are illustrative. Supply the selected **training state** URI. The backend owns sampling, charging, optimizer settings and checkpoint lifetimes. This call uses the live backend. A full run first samples one group for each of the four training tasks. Each group contains repeated attempts on one request. Keep all attempts, including invalid edits, negative gains and decisions to leave weights unchanged.

## Launch gate

Count only attempts with at least two nonempty sampled replies for the gate. Require a positive verified gain, a nonpositive outcome and within-request score variation. A failed gate writes an inconclusive report with the pilot observations and stops before optimization or testing. Pilot trajectories are never reused for updates.

## Shared exploration

One live collector follows the current policy-gradient branch. It takes a new snapshot before each training group, samples at temperature one, runs practice calls and obtains scores solely from the training reward panel. Every update uses a different request. The second branch replays the identical groups in order. This design compares the two objectives conditional on one shared exploration policy. It cannot establish which branch explores more effectively on its own.

For a group of size G, subtract the mean score within the request and divide each difference by 100G. Each generated token in that trajectory receives the resulting signed advantage. The [Tinker importance-sampling loss](https://tinker-docs.thinkingmachines.ai/tinker/losses/importance-sampling/) uses the recorded sampling log probabilities. Successful imitation uses [weighted cross-entropy](https://tinker-docs.thinkingmachines.ai/tinker/losses/cross-entropy/) with weight 1/G on every generated token of a positive-scoring attempt and zero elsewhere. Both objectives mask all prompt, history and tool tokens. Failed attempts still consume the same training positions. A group with zero signal contributes no loss gradient, though Adam momentum can still move the parameters.

The report compares trajectory hashes, subject executions, cases, sampled tokens, training positions, causal attention pair counts, turns and updates. The subject executes the shared training trajectories once. Each branch records equal exposure to those trajectories. Count the shared cost once, add pilot executions, then add the two independent evaluation costs. Timings and Tinker usage vary and are logged separately.

## Interpretation and restart

Only after both branches freeze, evaluate on the same 32 fresh requests from the reserved online split. Sampling for evaluation uses temperature zero. The paired difference is policy gradient minus imitation in percentage points. The 95% interval resamples requests within each task and conditions on this subject and training seed. It supports a case study. It cannot replace the independent-lineage primary test. If either arm receives no nonzero signal, or the exposures differ, the comparison is inconclusive.

The output directory includes a locked design, pilot attempts, one rollout shard per training update, per-branch progress and checkpoint URIs, evaluation rows and `online.json`. Restart with the same arguments and backend configuration before checkpoint expiration. The program resumes optimizer state every 50 updates and at the final update. It replays any already logged groups since the last checkpoint. A crash during an incomplete group can incur additional sampling work. The usage ledger is the record of those calls. A finished comparison returns its existing report.

`small=True` runs a single pilot group, smaller reward panels and four smoke-test requests. It exercises the same service interfaces and still uses live resources. The local tests in `tests/test_online.py` use the installed SDK's datum construction and simulated clients without network requests.
