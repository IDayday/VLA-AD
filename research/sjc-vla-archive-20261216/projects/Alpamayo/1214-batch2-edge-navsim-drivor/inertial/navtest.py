"""Re-rank the frozen NAVTEST pool causally, then re-score its selected trajectories."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from common import (COVERAGE, EGO_ACCEPTANCE, GROUPS, ROOT, SEED, atomic, read,
                    report_progress)
from geometry import INTERVAL, base_scores, choose, comfort, reference_states, rollout
from poollib.common import sha
from score import runtime


def init_rollout():
    global SIM
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    SIM = PDMSimulator(TrajectorySampling(num_poses=40, interval_length=INTERVAL))


def run_log(entries):
    # entries only contain observations and prediction heads. The cache's reference never enters.
    selected = {}
    output = []
    for token, ego, timestamp, previous, tracks, base, original in entries:
        if previous is None:
            j, ec0, ec1 = original, None, None
            sim = rollout(tracks[j:j+1], ego, SIM)[0]
            selected[token] = (timestamp, sim, sim)
        else:
            previous_timestamp, prior_base, prior_new = selected[previous]
            shift = round((timestamp - previous_timestamp) / 1_000_000 / INTERVAL)
            assert 1 <= shift <= 5
            simulated = rollout(tracks, ego, SIM)
            ec0 = bool(comfort(simulated[original:original+1], prior_base, shift)[0])
            compatibility = comfort(simulated, prior_new, shift)
            j = choose(base, compatibility)
            ec1 = bool(compatibility[j])
            selected[token] = (timestamp, simulated[original], simulated[j])
        output.append((token, original, j, ec0, ec1, tracks[j]))
    return output


def load_pool(source, group, accepted, roster):
    out = {}
    ties = 0
    for file, checksum in accepted["predictions_sha256"].items():
        path = source / file
        assert sha(path) == checksum
        with np.load(path, allow_pickle=False) as shard:
            indices = [i for i, token in enumerate(shard["token"]) if token in roster]
            if not indices:
                continue
            candidates = shard["candidates"][indices]
            logits = shard[f"{group}_logits"][indices]
            base = base_scores(logits)
            original = shard[f"{group}_id"][indices].astype(int)
            assert candidates.shape == (len(indices), 64, 8, 3) and base.shape == (len(indices), 64)
            assert np.isfinite(candidates).all() and np.isfinite(base).all() and (base >= 0).all()
            for row, j, selected in zip(indices, original, range(len(indices)), strict=True):
                token = str(shard["token"][row])
                assert token not in out and 0 <= j < 64
                assert np.array_equal(shard[group][row], candidates[selected, j])
                scores = base[selected]
                if int(scores.argmax()) != j:
                    # Preserve the recorded GPU choice when CPU sigmoid rounding breaks an exact tie.
                    assert float(scores.max() - scores[j]) <= 1e-7
                    scores[j] = np.nextafter(scores.max(), np.float32(np.inf))
                    ties += 1
                out[token] = (candidates[selected], scores, j)
    assert out.keys() == roster
    return out, ties


def parity(rows):
    init_rollout()
    from navsim.evaluate.pdm_score import get_trajectory_as_array

    checked = 0
    maximum = 0.0
    previous_exact = None
    for token, ego, timestamp, previous, paths, scores, original in rows:
        if checked == 8:
            break
        expected = SIM.simulate_proposals(reference_states(paths, ego), ego)
        actual = rollout(paths, ego, SIM)
        gap = float(np.abs(expected - actual).max())
        assert gap <= 2e-6, (token, gap)
        if previous and previous_exact and previous_exact[0] == previous:
            step = round((timestamp - previous_exact[1]) / 100_000)
            assert np.array_equal(comfort(expected, previous_exact[2], step),
                                  comfort(actual, previous_exact[3], step))
        previous_exact = (token, timestamp, expected[original], actual[original])
        maximum = max(maximum, gap)
        checked += 1
    return dict(candidates_checked=64 * checked, max_rollout_absolute_error=maximum)


def run(group, epoch, output, smoke):
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / f"runs/navtest-{group}/epoch-{epoch:02d}/seed-{SEED}"
    accepted = read(source / "accepted.json")
    identity = accepted["identity"]
    assert (accepted["status"], identity["seed"], identity["groups"], identity["total"]) == (
        "PASS", SEED, [group], COVERAGE)
    proof = EGO_ACCEPTANCE.with_name("inertial-ego-smoke.json") if smoke else EGO_ACCEPTANCE
    metadata = read(proof)
    assert metadata["status"] == "PASS"
    assert sha(metadata["file"]) == metadata["manifest_sha256"]
    runtime(2)
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping

    with Path(metadata["file"]).open("rb") as stream:
        context = pickle.load(stream)
    assert len(context) == metadata["coverage"]
    roster = context.keys()
    pool, ties = load_pool(source, group, accepted, roster)
    pairing = pd.DataFrame((dict(token=token, log_name=log, start_time=stamp / 1_000_000, frame_type=kind)
                            for token, (_, stamp, log, kind) in context.items()))
    mapping = infer_start_adjacent_mapping(pairing)
    logs = defaultdict(list)
    for token, (ego, timestamp, log, _) in sorted(context.items(), key=lambda row: (row[1][2], row[1][1])):
        logs[log].append((token, ego, timestamp, mapping.get(token), *pool[token]))
    parity_values = parity(max(logs.values(), key=len)) if smoke else {}
    rows = []
    with ProcessPoolExecutor(max_workers=min(len(os.sched_getaffinity(0)) - 1, len(logs)),
                             initializer=init_rollout) as workers:
        for result in workers.map(run_log, sorted(logs.values(), key=len, reverse=True)):
            rows.extend(result)
            report_progress(len(rows), len(context), "causal candidate re-ranking")
    tokens, old, new, before, after, plans = zip(*rows, strict=True)
    assert len(rows) == len(context) and set(tokens) == roster
    assert sum(v is not None for v in before) == len(mapping) == sum(v is not None for v in after)
    selection_path = output / "selected.npz"
    with selection_path.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, token=tokens, baseline=old, selected=new, plans=plans,
                 ec_base=[float(x) if x is not None else np.nan for x in before],
                 ec_rerank=[float(x) if x is not None else np.nan for x in after])
    selection_path.with_suffix(".tmp").replace(selection_path)
    for version in (1, 2):
        subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("rescore.py")),
                        str(version), group, str(source), str(output)], check=True)
    one, two = (read(output / f"navsim-v{version}/accepted.json") for version in (1, 2))
    pre = {"pdms": one["baseline"]["value"], "epdms": two["baseline"]["value"]}
    post = {"pdms": one["reranked"]["value"], "epdms": two["reranked"]["value"]}
    if not smoke:
        assert len(rows) == COVERAGE and all(math.isclose(pre[k], accepted["groups"][group][k], abs_tol=1e-10)
                                             for k in pre)
    result = dict(status="PASS", group=group, epoch=epoch, seed=SEED, checkpoint_sha256=identity["state"],
                  coverage=len(context), base=pre, reranked=post, delta={k: post[k] - pre[k] for k in pre},
                  pairs=len(mapping), changed=int(np.count_nonzero(np.array(old) != new)), cpu_rounding_ties=ties,
                  compatibility={k: float(np.mean([x for x in v if x is not None]))
                                 for k, v in (("base", before), ("reranked", after))},
                  metrics={"v1": one, "v2": two}, parity=parity_values,
                  source=str(source / "accepted.json"), selections=str(selection_path),
                  seconds=time.monotonic() - started)
    atomic(output / "accepted.json", result)
    print(output / "accepted.json", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=GROUPS)
    p.add_argument("epoch", type=int, choices=range(1, 11))
    p.add_argument("output", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    run(args.group, args.epoch, args.output.resolve(), args.smoke)
