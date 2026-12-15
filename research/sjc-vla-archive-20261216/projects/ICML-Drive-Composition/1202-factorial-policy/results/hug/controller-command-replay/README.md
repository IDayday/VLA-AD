# Fixed-state HUGSIM first-command replay

The registered observations are successive states visited by the original 81-reconstruction HUGSIM BB rollouts. Each saved observation contains the simultaneous IL and RL plans. We compare native BB, the whole supervised-clock BA transplant, the measured-speed cubic, and the fixed-distance BBA pace transplant. Geometry and settings match the established HUGSIM implementations. The iLQR solver uses its original half-second internal step and 2.7 m wheelbase. Its wall-clock limit is disabled. All 2,440 unique state-arm solves stopped before the original 100-update iteration cap. Consecutive commands are separated by the simulator's 0.25 s decision step.

The source simulator saves post-step box heading and the next predecision speed. Inverting the velocity-updated bicycle yaw step gives the steering angle for that next state. The runner verifies speed from displacement and acceleration from speed increments. To cross-check the recorded steering, it also recovers adjacent forward headings from planar displacement. At the selected decisions, the recovered original BB action must match an iterate on the uncapped BB solve. The deployed wall-clock-limited solver can exit at an earlier iterate. In two decisions, the following state was below the threshold for recovering steering and only the actual acceleration could be compared.

Registration considered 5,328 BB decision states. There were 5,004 adjacent pair slots after removing the first two start positions and requiring the subsequent record of both actual acceleration commands. Of those slots 4,281 satisfied the two-state speed and steering criteria. Hashing selected 322 pairs. No reconstruction was dropped. Eighty contributed four pairs and the six-decision KITTI-360 reconstruction `kitti360/scene-6380_6580-medium-01` contributed its two eligible pairs.

The endpoint is the absolute change in the first commanded longitudinal acceleration between the two observations divided by 0.25 s. Aggregate pairs within each reconstruction, then weight each reconstruction equally. The acceptance receipt includes matched reconstruction and source-cluster bootstrap intervals over 5,000 draws. This measures variability of counterfactual commands on the RL state distribution. Commands are evaluated without advancing the simulator, and each policy's on-policy execution may differ.

- [Frozen registration](protocol.json)
- [Four-domain pilot](pilot.json)
- [Individual paired actions and original-command checks](pairs.jsonl)
- [Final receipt and exact intervals](acceptance.json)
- [Runner](../../../src/hug/command_replay.py)
- [Standalone manuscript paragraph](../../../paper/sections/hug-command-replay.tex)

From the task root, the registration and replay can be reproduced with four DSW CPU workers.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python3 -B src/hug/command_replay.py register
python3 -B src/hug/command_replay.py pilot --workers 4
python3 -B src/hug/command_replay.py run --workers 4
```
