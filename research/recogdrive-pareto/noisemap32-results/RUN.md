# R32 execution record

Coordinator UTC: 2026-12-27T08:28:20.048619+00:00

Seed 901931. Six arms, each 20 epochs / 26,600 sampled batches / 27,238,400 training feedback calls. A uses two optimizer updates per sampled batch; B–F use one.

Two allocated 16-PPU nodes. Node a runs B/F/D; node b runs A/E/C. Each arm uses four devices. Four devices per node evaluate independently. Four CPU simulator processes per rank. Separate output roots and queue writers; cache counts run on node a.

| Arm | Node | State | Completed sampled batches | Training feedback calls | Optimizer steps |
|---|---|---|---:|---:|---:|
| A | b | running | 146 | 149504 | 292 |
| B | a | running | 215 | 220160 | 215 |
| C | b | running | 215 | 220160 | 215 |
| D | a | running | 215 | 220160 | 215 |
| E | b | running | 215 | 220160 | 215 |
| F | a | running | 214 | 219136 | 214 |

Training progress comes directly from completed batch records. Feedback totals count sampled trajectories once, including A's two sweeps. Evaluation logical/actual/reused calls and fixed sums are exported separately for each panel.

Original D0 epoch200, per-token VLM features, intent design and NAVSIM caches are reused directly. No SFT, dataset generation, historical file verification, result analysis, ranking or score-based scheduling is performed. Model weights, per-frame outputs and private paths are excluded.

Raw per-device utilization/memory/power observations are in each node's devices.jsonl.gz. The requested utilization target is 70% per card; observations are retained without claiming every card meets it. Node clock timestamps are retained as observed; batch durations use monotonic clocks.

Runtime adaptations: direct token-cache reads; detached node entry with a lock and reservation-load restoration; per-task retries from rolling state; live batch progress; configurable per-device microbatch with fixed global batch 64; coalesced gradient communication. Algorithms, seeds, noise keys, reward rules, learning rates, global batch and 20-epoch budget remain fixed.

Technical records are in technical.json. Initial environment setup succeeded on both nodes; subsequent process failures are recorded with exit codes and retry state. No other research job is stopped.
