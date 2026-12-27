# R32 execution record

Seed 901931. Arms A–F: 20 epochs, 26,600 sampled batches and 27,238,400 training feedback calls per arm. A has two optimizer updates per sampled batch; B–F have one. All arms retain the fixed submitted algorithm and schedule.

Two allocated nodes, each with 16 PPU devices. Node a runs B/F/D; node b runs A/E/C. Each learner receives four devices (0–3, 4–7, 8–11); devices 12–15 evaluate independently. Four simulator processes per training rank and evaluation worker. Cache counters run on node a alongside training. Each node has a separate private output root.

The detached node entry processes have been launched. Runtime environment preparation is in progress; no completed training steps or feedback calls are claimed at this stage. Raw per-device utilization is sampled every 30 seconds; the requested utilization target is 70% per device and has not yet been established for training.

The node entry temporarily pauses its allocation's reservation load and restores that load on exit. No other research job is stopped. Inputs are read from the existing D0 epoch200 checkpoint, original per-token VLM cache and existing scene/simulator caches. No SFT, feature extraction, dataset rebuilding, file integrity procedure or result analysis is run.

Technical adaptations: direct per-token feature reads when a node has no original memmap; a private environment file; dependency extraction into node-local runtime storage; detached execution with a node lock and load restoration; raw utilization telemetry; live per-step progress; automatic per-task technical retries from rolling state. Failed tasks do not stop other learners.

Started UTC: 2026-12-27T08:21:36.919868+00:00

Public numerical records are emitted separately under `data/node-a` and `data/node-b`. Private inputs, weights, per-frame scores and trajectories remain outside this repository. Subsequent entries record only execution facts and fixed counters.
