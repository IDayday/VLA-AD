# R33 execution record

Recorded UTC: 2026-12-27T17:12:58.754404+00:00

Seed 901931. X/Y/Z use the fixed R33 formulas, panels, epochs and keys. No training, parameter fitting, result analysis, checkpoint selection or subjective annotation is performed.

This is an independent checkout and private output root. R32 code, configuration, schedulers, processes, resource allocations, caches and publication remain unchanged. Existing queue states, completed scores, checkpoints, features and maps are read only.

| Task class | Completed | Running | Ready | Waiting |
|---|---:|---:|---:|---:|
| cache | 24 | 0 | 0 | 17 |
| packet | 2 | 0 | 0 | 2 |
| device | 42 | 0 | 0 | 18 |

Returned or persisted trajectory generations: 40494. Returned or persisted simulated trajectory scores: 40494. Logical supplementary calls for completed jobs: 40494. Calls for unfinished work and recorded retry returns are reported separately in calls.json.

Runtime adaptations are confined to R33: bounded transient-I/O retries, independent orchestration, per-job retry scheduling, returned-call accounting and per-row reuse of generated plans and simulator states. Mathematical event definitions and semantic thresholds are unchanged.

New checkpoints are consumed independently per completed arm. Epochs 5/10/15/20 and final extra jobs remain in the original agenda. Under the latest user resource decision, R33 has no dedicated device reservation. The R34-first controller submits opportunistic work and requests saved-row yielding when higher-priority work is ready. CPU caches and publication continue.

Public output contains fixed additive counts and sanitized task state only. Models, identifiers, per-frame outputs, tracks, maps, private locations, review packets and blind mappings remain private. Packet counts describe unlabelled material, with zero reviewers assigned.

The original R33 device coordinator encountered transient OSError errno 116 and ended an in-progress semantic job. The persisted prefix was reused. Before per-request call logging was enabled, the last interrupted row could contain up to 16 unrecorded generation calls; that historical interruption overhead is not filled with an inferred value. This accounting limitation is retained in calls.json. R32 was not changed.
