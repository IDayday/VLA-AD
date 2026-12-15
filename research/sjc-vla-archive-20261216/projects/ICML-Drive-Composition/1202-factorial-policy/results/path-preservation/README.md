# Spatial path retention on matched NAVTEST tokens

Distances are paired to each model's native RL path. The submitted polyline starts at the current ego position and visits the eight submitted poses in time order. The tracked polyline starts at the shared initial state, then visits the 40 four-second 10 Hz rear-axle XY positions. Both tracking paths are expressed with a common translation. They already share a world coordinate orientation.

For an arc length parameterization G with total length L, points at normalized fraction u are G(u L). Between consecutive knots of the union of both polylines' normalized arc knots, the displacement vector between the two interpolated points is affine. Its Euclidean norm is convex and is maximized at an interval endpoint. The runner thus gives the exact ordered, normalized-arc distance for the polylines to floating-point precision. Repeated positions contribute zero length. A stationary path represents a constant point. The maximum includes the terminal position difference and is sensitive to traversal order, orientation, and covered range. There is no alignment search or unconstrained nearest-point matching.

The turn criterion is fixed from the native RL request, 15–45 m inclusive and absolute submitted terminal heading above 45 degrees. For Qwen it matches the previously registered figure panel with 1,081 tokens, including its median selected token. Quantiles are descriptive across the stated cohort. Per-scene columns give distances, endpoint deviations and original arc lengths. The direct pose cubic is the existing observed-initial-twist control. Additional comparisons include the free clock, free initial twist pose cubic, and the projected two-head residual.

The two Qwen score directories have hash-verified identical case bindings, submitted BB and LOW arrays and initial 10 Hz tracker states. Relative to the duplicate outputs, the tracked XY arrays are exactly equal. Remaining state channels differ at machine precision. The results use the clock-run tracks for BB and LOW.

The raw-camera ReCogDrive extension reconstructs proposals with the scorer's hash-verified controller code and its original two-head predictions. The ego twist is reused from the identically bound Qwen frame. Source file, previous token and both frame timestamps match. Its tracked positions come from the accepted raw-front v2 scorer. The turn rule selects 1,089 of its own native predictions.

- [Qwen scene table](qwen-scenes.csv.gz) · [Qwen summary and provenance](qwen-summary.json)
- [Raw-camera ReCogDrive scene table](recog-raw-scenes.csv.gz) · [ReCogDrive summary and provenance](recog-raw-summary.json)
- [Qwen runner](../../src/path_preservation.py) · [ReCogDrive runner](../../src/path_preservation_recog.py)
- [Standalone appendix](../../paper/sections/path-preservation.tex)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python3 -B src/path_preservation.py --workers 4
python3 -B src/path_preservation_recog.py --workers 4
```
