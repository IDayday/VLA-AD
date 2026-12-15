# Fresh HUGSIM menus and native outcomes

`inputs/fresh-menus/roster.json` freezes the 122 physical anchors outside the original 73. The original 16 development anchors define 13 training recordings out of 49 in the parent population. Of the fresh anchors, 55 represent 12 training recordings and 67 represent 33 test recordings. The other four recordings have only original anchors. The original 73 separate into 35 training anchors and 38 references by the same recording rule.

The candidate order is RL greedy 0–1, IL greedy 0–1, RL sampled 0–1, IL sampled 0–1, and Alpamayo 1.5 draws 0–1. Seeds and the factual slow/fast history follow the preceding frozen procedures. The actual pre-decision camera images are used. Each added Alpamayo exposure is rendered at its true history time and checked against the original focal pixels. Existing verified supplements are used where available.

## Public and target interfaces

The public menu is `results/fresh-menus/public/{train,test}/<id>.json`. It contains IDs for grouping, slot and world names, ten ego-local paths of shape `[10,17,3]` in forward/left/yaw coordinates, six displacement arrays of shape `[6,17]`, ten preregistered route eligibility flags, and the original-slot alias map. Both arrays include the initial state with 0.25-second spacing. `aliases[i]` gives the first original zero-based slot with truly identical applied controls. `canonical_slots` lists those original representatives in increasing order. The source object uses digests and a factual history label. The public file excludes actor boxes, global map poses, backgrounds, feedback, and native timings.

The target file is `results/fresh-menus/truth/{train,test}/<id>.json`. In `failure_grid[world][slot]`, one denotes a native failure. All 60 original cells are actually run, including aliases. Four separately counted calls check restart and rendering equivalence. The receipt contains per-cell contacts/termination/time, independent full-geometry bits and equality status, the public SHA-256, native source identities, and private input hashes. The aggregate `ACCEPTED.json` in each split directory binds all accepted per-anchor SHA-256 digests. An incomplete split gets `INCOMPLETE.json` and lists absent or rejected anchors with its frozen population intact.

## Prospective gate

The prospective truth stage waits in the public pool for `inputs/learning/PREDICTIONS_LOCK.json` with `status=accepted`. It also requires the accepted test-public aggregate. At runtime it verifies the following fields against the actual files.

| Field | Binding |
| --- | --- |
| `fresh_test_public_sha256` | SHA-256 of `results/fresh-menus/public/test/ACCEPTED.json` with the full 67 frozen IDs |
| `fresh_test_prediction_file` | A path relative to this study, located under `inputs/learning/` or `results/learning/` |
| `fresh_test_prediction_sha256` | SHA-256 of that complete prospective prediction file |

The header and each outcome receipt preserve the lock, public acceptance and prediction hashes. The truth worker checks the per-anchor public hash before opening its private scoring packet. Public-input generation has no native truth stage.

## Execution

The old study and the model/engine assets are read-only. The native engine map cache is copied to `tmp/fresh-menus/runtime`. Each rank writes temporary and application caches below this study. The single allowed DLC job is `dlcapsaa397jh5ti`. Its exact host, original tmpfs admission marker and assigned visible-device count are checked at entry.

```sh
bash src/fresh_menus/run.sh freeze
python3 -B src/fresh_menus/submit.py all
```

`submit.py` declares separate training, prospective public and prospective truth jobs. The prospective truth worker is gated both by the public pool and by the SHA-256 checks. Phase logs and the original public-pool receipts are in `logs/fresh-menus/`.

To independently verify completed artifacts and their original-slot counts, run the appropriate command from the study directory.

```sh
python3 -B src/fresh_menus/verify.py train --with-truth
python3 -B src/fresh_menus/verify.py test
python3 -B src/fresh_menus/verify.py test --with-truth
```
