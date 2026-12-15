"""Merge verified B23 S0 feedback, recompute cross-candidate EC, and solve S0 Oracle."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import os
from pathlib import Path
import time

import numpy as np

from s0_feedback import B16, ROOT, common, progress


def edge_table(now, past, gap):
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import (
        ego_is_two_frame_extended_comfort,
    )
    assert 0 < gap < .55, gap
    overlap = round(gap / .1)
    now = now[:, 0, :-overlap]
    past = past[:, 0, overlap:]
    k, t, d = now.shape
    x = np.broadcast_to(now[:, None], (k, k, t, d)).reshape(-1, t, d)
    y = np.broadcast_to(past[None], (k, k, t, d)).reshape(-1, t, d)
    values = ego_is_two_frame_extended_comfort(x, y, np.arange(t) * .1)
    return values.reshape(1, k, k).astype(np.uint8)


def main(args):
    began = time.monotonic()
    common.environment("merge_s0/" + args.out.name + "_" + str(os.getpid()), "v2")
    from b13_v2_policy_math import compose, oracle
    from b13_v2_metric import ec

    manifest = common.read(B16 / "resources/PHYSICAL_INPUTS.json")
    data = common.read(manifest["cases"]["path"])
    cases = data["cases"]
    n = len(cases)
    metadata = common.read(common.NV / "resources/DATA.json")
    bank = common.read(args.bank)
    bank_reference = common.ref(args.bank)
    k = bank["K"] + 1
    with np.load(bank["library"]["path"]) as library:
        fixed = library["delta"].copy()
    assert fixed.shape == (k, 384)
    by_token = {c["token"]: c["global_index"] for c in cases}
    prev = np.array([by_token[c["previous"]] if c["previous"] else -1 for c in cases])
    assert all(p < 0 or cases[p]["population"] == cases[i]["population"] for i, p in enumerate(prev))
    assert all(c["global_index"] == i for i, c in enumerate(cases))

    covered = set()
    files = {}
    for folder in args.src.glob("rank*"):
        receipt = common.read(folder / "COMPLETE.json")
        assert receipt["bank"] == bank_reference and receipt["noises"] == [0]
        assert receipt["mode"] == "formal" and receipt["candidates"] == k
        ids = receipt["indices"]
        assert not covered.intersection(ids)
        covered.update(ids)
        files.update((i, folder / f"{i:06d}.npz") for i in ids)
    assert covered == set(range(n))
    if (args.out / "COMPLETE.json").exists():
        raise FileExistsError(args.out / "COMPLETE.json")
    args.out.mkdir(parents=True, exist_ok=True)
    shapes = dict(per_scene_delta=(n,k,384), clipped=(n,k), trajectories=(n, k, 1, 8, 3), components=(n, k, 1, 6),
                  terms=(n, k, 1, 3), conditional_marginal=(n, k, 1),
                  conditional_own=(n, k, 1), edge=(n, 1, k, k))
    arrays = {key: np.lib.format.open_memmap(
        args.out / (key + ".npy"), mode="w+", shape=shape,
        dtype=np.uint8 if key in ("edge","clipped") else np.float32 if key in ("trajectories","per_scene_delta") else np.float64,
    ) for key, shape in shapes.items()}
    teacher_indices = np.array(data["teacher32"], dtype=np.int64)
    assert len(teacher_indices) == 32768
    lookup = {int(i): j for j, i in enumerate(teacher_indices)}
    teacher = np.empty((len(teacher_indices), k, 8, 3), np.float32)

    def load(index):
        with np.load(files[index], allow_pickle=False) as z:
            assert int(z["index"]) == index
            scored = {key: z[key] for key in shapes if key != "edge"}
            if index in lookup:
                scored["teacher_final"] = z["teacher_final"]
            if prev[index] < 0:
                scored["edge"] = np.zeros((1, k, k), np.uint8)
            else:
                with np.load(files[int(prev[index])], allow_pickle=False) as past:
                    start, earlier = float(z["start_time"]), float(past["start_time"])
                    current_states, previous_states = z["states"], past["states"]
                    edge = edge_table(current_states, previous_states, start - earlier)
                    if index < 96:
                        for a in [0, k - 1]:
                            for b in [0, k - 1]:
                                expected = ec(
                                    dict(start_time=start, ego_simulated_states=current_states[a, 0]),
                                    dict(start_time=earlier, ego_simulated_states=previous_states[b, 0]),
                                )
                                assert edge[0, a, b] == expected
                    scored["edge"] = edge
        return index, scored

    with ThreadPoolExecutor(max_workers=16) as pool:
        order = iter(range(n))
        pending = {pool.submit(load, next(order)) for _ in range(32)}
        done = 0
        while pending:
            completed, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                i, values = future.result()
                for key in shapes:
                    assert np.isfinite(values[key]).all()
                    arrays[key][i] = values[key]
                if i in lookup:
                    teacher[lookup[i]] = values["teacher_final"]
                j = next(order, None)
                if j is not None:
                    pending.add(pool.submit(load, j))
                done += 1
            if done % 512 < 32:
                progress(done, n, "B23_S0_EC_merge")
    assert done == n and np.isfinite(teacher).all()
    for a in arrays.values():
        a.flush()
    np.save(args.out / "previous.npy", prev)
    np.save(args.out / "fixed_delta.npy", fixed)
    teacher_path = args.out / "TEACHER32.npz"
    np.savez(teacher_path, indices=teacher_indices, final_states=teacher)
    rows = []
    for pop, indices in metadata["indices"].items():
        ids = np.asarray(indices, dtype=np.int64)
        to_local = np.full(n, -1, np.int64)
        to_local[ids] = np.arange(len(ids))
        previous = np.where(prev[ids] < 0, -1, to_local[prev[ids]])
        terms, edge = arrays["terms"][ids], arrays["edge"][ids]
        base = compose(terms, edge, previous, np.zeros(len(ids), dtype=np.int64))
        expected = np.array([cases[i]["base_own"][:1] for i in ids])
        error = float(np.abs(base - expected).max())
        assert error < 1e-8, (pop, error)
        choice, score = oracle(terms, edge, previous)
        path = args.out / f"{pop}_ORACLE.npz"
        np.savez(path, indices=ids, choice=choice, selected_ePDMS=score, Base_ePDMS=base)
        rows.append(dict(population=pop, scenes=len(ids), S0_Base=float(base.mean()),
                         S0_joint_oracle=float(score.mean()), base_reconstruction_error=error,
                         result=common.ref(path)))
    common.atomic(args.out / "COMPLETE.json",
                  dict(status="COMPLETE_B23_S0_FEEDBACK_AND_ORACLE",
                       bank=bank_reference, scenes=n, noises=[0], K=bank["K"],
                       source=str(args.src), arrays={key: str(args.out / (key + ".npy")) for key in shapes},
                       previous=str(args.out / "previous.npy"), teacher_final=common.ref(teacher_path),
                       fixed_delta=str(args.out / "fixed_delta.npy"), rows=rows,
                       per_scene_delta=str(args.out / "per_scene_delta.npy"),
                       physical_edit_RMS=np.sqrt(np.square(arrays["per_scene_delta"]).mean(axis=-1)).mean(axis=0).tolist(),
                       cap_application_rate=arrays["clipped"].mean(axis=0).tolist(),
                       wall_seconds=time.monotonic() - began))
    progress(n, n, "B23_S0_EC_merge")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    main(p.parse_args())
