# R32 execution record

Coordinator UTC: 2026-12-27T21:31:33.403104+00:00

Seed 901931. Six arms, each 20 epochs / 26,600 sampled batches / 27,238,400 training feedback calls. A uses two optimizer updates per sampled batch; B–F use one.

Two allocated nodes, each with 16 PPU devices, 176 usable CPU cores and 1,843,396,608 kB MemTotal. Node a runs B/F/D; node b runs A/E/C. Each arm uses four devices. Four devices per node are reserved for independent evaluation. Simulator and reader concurrency are recorded in each arm's exported runtime metadata. Separate output roots and queue writers; cache counts run on node a.

| Arm | Node | State | Completed sampled batches | Training feedback calls | Optimizer steps |
|---|---|---|---:|---:|---:|
| A | b | completed | 26600 | 27238400 | 53200 |
| B | a | completed | 26600 | 27238400 | 26600 |
| C | b | completed | 26600 | 27238400 | 26600 |
| D | a | completed | 26600 | 27238400 | 26600 |
| E | b | completed | 26600 | 27238400 | 26600 |
| F | a | completed | 26600 | 27238400 | 26600 |

Training progress comes directly from completed batch records. Feedback totals count sampled trajectories once, including A's two sweeps. Evaluation logical/actual/reused calls and fixed sums are exported separately for each panel.

Original D0 epoch200, per-token VLM features, intent design and NAVSIM caches are reused directly. No SFT, dataset generation, historical file verification, result analysis, ranking or score-based scheduling is performed. Model weights, per-frame outputs and private paths are excluded.

Raw per-device utilization/memory/power observations are in each node's devices.jsonl.gz. The requested utilization target is 70% per card; observations are retained without claiming every card meets it. Node clock timestamps are retained as observed; batch durations use monotonic clocks.

All six arms use one shared execution-profile.json. The original effective batch is 4 ranks × microbatch 2 × accumulation 8 = 64 scenes. Throughput v2 uses 4 × 8 × 2 = 64; v3/v4 use 4 × 16 × 1 = 64. The original cosine learning-rate schedule, AdamW settings, seeds, noise keys, algorithms and 20-epoch budget remain fixed. Per-arm runtime metadata records actual activation steps, workers and retained previous settings.

Runtime optimizations include packed gradient communication, retaining GPU inputs between rollout and backward, parallel per-token feature reads and additional independent CPU simulator workers. Training workers may use the existing equivalent array state conversion and disjoint-envelope map pruning; evaluation retains the original simulator path. Evaluation may partition existing panel rows across two processes on the same device, retaining one-scene/one-trajectory calls, fixed keys and the original full-panel sums and denominators.

V4 additionally stages only the next batch's inputs on CPU and uses the existing sharing.transform prediction operations for the actor and frozen reference. R32 does not consume the original forward's per-layer CoT diagnostic scalars; omitting those diagnostic updates avoids repeated device-to-host synchronization. CUDA graph replay remains disabled. New execution-profile versions request a saved-batch reload; the 75 worker exit code is an intentional reload, although torchrun reports it as launcher exit code 1.

Read-only CPU prefetch warms existing feature pages. Saved-boundary handoffs preserve weights and optimizer state; their counters are recorded in technical.json. No completed batch is deliberately discarded. A supervisor resumes the same private output root, and the publication daemon continues fixed milestone commits. Raw hardware observations include transition periods and idle evaluation devices; those periods must not be presented as sustained training utilization.

Technical records are in technical.json. Initial environment setup succeeded on both nodes. The coordinator observed transient shared-filesystem OSError errno 116 during publication; publication retries continued and training remained active. Bounded retries for transient I/O are now included in the R32 entry code. Subsequent process failures are recorded with exit codes and retry state. No other research job is stopped.
