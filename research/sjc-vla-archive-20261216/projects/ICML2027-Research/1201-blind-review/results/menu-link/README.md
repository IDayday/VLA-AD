# Native methods and learning-board crosswalk

`crosswalk.json` maps the native methods anchor codes to zero-based rows in the learning board's `train_*` and `test_*` arrays. The correspondence was checked against the original anchor identities, exact ordered ego paths, all six displacement scripts, and each source recording. Only anonymous codes, row numbers and fingerprints are included.

Run from this directory with Python 3.10+ and NumPy. In the study directory layout the defaults point to the adjacent releases. When the releases have been extracted into separate sibling folders, give their relative paths explicitly.

```sh
python -I -B verify_links.py
python -I -B verify_links.py --methods ../methods --board ../learning/board.npz
```

The verifier reads the released native first-terminal events, recomputes the labels and trajectory scripts, and matches all 7,320 cells in their original world and slot order. It also checks ordered path fingerprints, control aliases, route eligibility and the recording partition within each split. Of 90 learning-board training rows, 55 link to fresh native receipts and 35 are historical rows outside the native methods package. All 67 learning-board test rows are linked. The check reuses published receipts and executes no model or simulator.
