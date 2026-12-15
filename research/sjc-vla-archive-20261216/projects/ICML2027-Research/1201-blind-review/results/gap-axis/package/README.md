# Known-dimensions replay

This add-on recomputes the separating-axis intervals, oracle query traces and exact retrospective certificates for the experiment “Known dimensions and a single unknown gap.” It uses archived anonymous outcomes from native rollouts. The geometry and query policies run in Python.

## Requirements

Python 3.10 or newer, NumPy and SciPy with `scipy.optimize.milp`. The reference run uses Python 3.12, NumPy 1.26.0 and SciPy 1.16.3. The scripts work offline.

## Included checks and real development data

Run from this directory. Use fresh output paths for every replay.

```sh
python -I -B gap_axis.py --self-test
python -I -B gap_axis.py --data demo-data --split development --output development-replay
python -I -B summarize.py --input development-replay --manifest demo-data/manifest.json --output development-summary.json
```

The self-test checks a disconnected foreground set, a singleton endpoint, exact certificate sizes and threshold query bounds against constructed data. `demo-data` contains two real anonymous numeric driving reconstructions and their native-oracle receipts. The development command should report 2 reconstructions. Expected nominal query totals are 72 local Bayes, 48 independent rank search, 24 shared generalized binary search (GBS) and 27 dedicated bisection.

## Full 57-reconstruction result

Use the supplementary material's anonymous confirmation corpus under `data/formal/`. The expected manifest SHA-256 is `c3dfc8ffd8ec2295d4133747f7970cf7b4a1d9206663c58d256fae9295bb6675`. The directory must include the manifest and its referenced numeric JSON files.

Place the scripts in the supplement root containing `data`, then run:

```sh
python -I -B gap_axis.py --data data/formal --split confirmation --workers 4 --output confirmation-replay
python -I -B summarize.py --input confirmation-replay --manifest data/formal/manifest.json --output confirmation-summary-generated.json
```

If this add-on is kept as a subdirectory of the supplement root, use `../data/formal` in those commands. The expected nominal totals are 1,174 local Bayes, 1,198 independent rank search, 598 shared GBS and 728 dedicated bisection, across 2,736 native-oracle labels from 38 recordings. Guarded totals are 1,182 local Bayes and 609 shared GBS. Compare with the included `confirmation-summary.json`. CPU timings are specific to the running environment. Query counts, traces, shape coverage and lower bounds are reproducible. Platforms with different `numpy.longdouble` precision may have different endpoint rounding counts in the independent SAT audit. The analytic support keeps closed endpoints and the 1 mm guard retains ambiguous outcomes.

`gap_axis.py` presents each policy with paths, prescribed relative displacement, the exact vehicle dimensions, route eligibility and a bit callback. Each input's checksum is verified before replay. An incomplete or corrupted input does not produce a completion receipt. The miniature numeric corpus has no images, weights or original simulator assets. The main supplementary material gives original data and simulator provenance.

To audit archived lead-contact flags at the true gap, run the following with the same full-corpus path. This audit is offline. The true gap is never passed to a query policy.

```sh
python -E -B audit_native.py --data data/formal --output native-frame-audit-generated.json
```

The audit compares 38,080 frame flags through native termination across the 2,736 native queries. Expected mismatches are zero. The included audit receipt records the same counts.
