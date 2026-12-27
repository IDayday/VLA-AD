# R34 execution adaptations

The run and publication checkouts are separate. All private products use a new
persistent output root. R32 and R33 inputs, processes, resources, queues and
publication services remain unchanged.

The platform rejected six devices per worker. Its quota also rejected the
fractional eight-device resource configuration. A new independent allocation
was submitted using the existing sixteen-device quota specification: 176 CPUs,
16 PPUs, 1758 GiB memory and 64 GiB shared memory, with the existing image,
mounts, network and priority. These are resource requests until the platform
reports the allocation running.

The allocation runs two disjoint four-device training slots and eight single
device diagnostic/evaluation slots. Before the shared reference is ready, idle
training devices can build its eight shards. G1 and G2 each retain 20 epochs,
26600 global batches and 27238400 training feedbacks. The R32 execution profile
is copied once into private R34 storage and remains frozen. Algorithm, seeds,
sampling, loss definitions, rewards, learning rate, global batch and dual update
rules are unchanged. G0 seed 901931 only references existing R32 E records.

CPU input preparation freezes the original training-fold candidate order once
in private storage and publishes only its row counts and eight shard sizes.
The device shards consume this same order; no existing dataset is rebuilt.
The logical reference budget is separate from completed simulation feedback.

`allocation34.sh` starts `node34.py` inside the new allocation. The dispatcher
retries failed R34 tasks with bounded backoff while other tasks continue.
Checkpoint-dependent tasks remain in the fixed original agenda. No R32 or R33
process is stopped or restarted.

`service34.py` is a persistent CPU-only publisher. It uses a separate checkout,
the existing Git authentication, ordinary fetch/rebase/push and the supplied
result export allowlist. Initial state, task completions, reference progress,
the first 200 training batches, epoch boundaries and periodic progress trigger
incremental publications. Model weights, private locations, scene identities,
raw logs, features, tracks and paired source material remain private.

R34-2 currently has no bound compatible evaluation-fold paired observation and
NAVSIM V1 source. It records `source_unavailable`; no route-masking substitute
is run. This does not block reference building, R34-1, R34-3 or G1/G2.

No additional preflight, artifact verification, checksum generation, historical
reproduction or test program is executed. Runtime recovery uses task exit codes,
completion markers and saved R34 products.
