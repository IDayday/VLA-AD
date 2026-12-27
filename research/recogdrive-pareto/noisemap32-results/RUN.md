# R32 execution record

Coordinator UTC: 2026-12-27T09:44:34.817018+00:00

Seed 901931. Six arms, each 20 epochs / 26,600 sampled batches / 27,238,400 training feedback calls. A uses two optimizer updates per sampled batch; B–F use one.

Two allocated nodes, each with 16 PPU devices, 176 usable CPU cores and 1,843,396,608 kB MemTotal. Node a runs B/F/D; node b runs A/E/C. Each arm uses four devices. Four devices per node are reserved for independent evaluation. Four CPU simulator processes per rank. Separate output roots and queue writers; cache counts run on node a.

| Arm | Node | State | Completed sampled batches | Training feedback calls | Optimizer steps |
|---|---|---|---:|---:|---:|
| A | b | running | 1884 | 1929216 | 3768 |
| B | a | running | 2830 | 2897920 | 2830 |
| C | b | running | 2888 | 2957312 | 2888 |
| D | a | running | 2857 | 2925568 | 2857 |
| E | b | running | 2863 | 2931712 | 2863 |
| F | a | running | 2823 | 2890752 | 2823 |

Training progress comes directly from completed batch records. Feedback totals count sampled trajectories once, including A's two sweeps. Evaluation logical/actual/reused calls and fixed sums are exported separately for each panel.

Original D0 epoch200, per-token VLM features, intent design and NAVSIM caches are reused directly. No SFT, dataset generation, historical file verification, result analysis, ranking or score-based scheduling is performed. Model weights, per-frame outputs and private paths are excluded.

Raw per-device utilization/memory/power observations are in each node's devices.jsonl.gz. The requested utilization target is 70% per card; observations are retained without claiming every card meets it. Node clock timestamps are retained as observed; batch durations use monotonic clocks.

Active launch: original per-device microbatch 2 and four devices per learner, with direct token-cache reads, detached node ownership, reservation-load restoration and an independent publication daemon. Eight read-only CPU threads per node warm the OS page cache for the next 16 existing training batches; this creates no dataset or model and does not interrupt learners. A waiting supervisor resumes the same output root if the original queue exits before all assigned work finishes. Implemented for subsequent process starts: per-task retries, live batch progress, configurable microbatch with fixed global batch 64, and coalesced gradient communication. Algorithms, seeds, noise keys, reward rules, learning rates, global batch and 20-epoch budget remain fixed.

Technical records are in technical.json. Initial environment setup succeeded on both nodes. The coordinator observed transient shared-filesystem OSError errno 116 during publication; publication retries continued and training remained active. Bounded retries for transient I/O are now included in the R32 entry code. Subsequent process failures are recorded with exit codes and retry state. No other research job is stopped.
